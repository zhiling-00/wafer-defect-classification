import json, time, random, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from mamba_ssm import Mamba

SEED = 123

def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # CUDNN determinism where supported; some Mamba CUDA kernels may still be nondeterministic.
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

set_seed()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_AMP = torch.cuda.is_available()
print("Device:", DEVICE)


# ====== 1. Load every preprocessing input =====

PREPROCESSED_DIR = Path("/kaggle/input/datasets/kohzhiling/mamba-ablation-dataset/model_ablation_dataset")

ORIGINAL_PATH=PREPROCESSED_DIR/"original"/"original_wafer_maps.npy"
SOFT_PATH=PREPROCESSED_DIR/"soft_optics"/"soft_optics_maps_s2.npy"
LABELS_PATH=PREPROCESSED_DIR/"labels.npy"
SPLITS_PATH=PREPROCESSED_DIR/"split_indices.npz"
METADATA_PATH=PREPROCESSED_DIR/"metadata.json"

for p in [ORIGINAL_PATH,SOFT_PATH,LABELS_PATH,SPLITS_PATH,METADATA_PATH]:
    if not p.exists():
        raise FileNotFoundError(f"Missing: {p}")

original_maps=np.load(ORIGINAL_PATH).astype(np.float32)
soft_optics_maps=np.load(SOFT_PATH).astype(np.float32)
labels=np.load(LABELS_PATH).astype(np.int64)

splits=np.load(SPLITS_PATH)
train_idx=splits["train_idx"]; val_idx=splits["val_idx"]; test_idx=splits["test_idx"]

with open(METADATA_PATH,"r",encoding="utf-8") as f:
    metadata=json.load(f)
NUM_CLASSES=int(metadata["num_classes"])

print("Original:", original_maps.shape)
print("Soft:", soft_optics_maps.shape)
print("Classes:", NUM_CLASSES)


BATCH_SIZE=128
EPOCHS=20
PATIENCE=4
LR=5e-4
WEIGHT_DECAY=1e-4
NUM_WORKERS=2

CNN_CHANNELS=32
D_MODEL=64
D_STATE=16
D_CONV=4
EXPAND=2
N_MAMBA_LAYERS=2
DROPOUT=0.25
N_RADIAL_SECTORS=4


# ===== 2. Dataset modes =====

H, W = original_maps.shape[1:]

class WaferAblationDataset(Dataset):
    def __init__(self, indices):
        self.indices = indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        idx = self.indices[i]

        # Channel 0: Original wafer map
        # Channel 1: Soft Adaptive OPTICS map
        x = np.stack([
            original_maps[idx],
            soft_optics_maps[idx]
        ], axis=0)  # (2, H, W)

        x = torch.from_numpy(
            np.ascontiguousarray(x)
        ).float()

        y = torch.tensor(
            int(labels[idx]),
            dtype=torch.long
        )

        return x, y


# DataLoaders
def make_loaders():
    train_ds = WaferAblationDataset(train_idx)
    val_ds = WaferAblationDataset(val_idx)
    test_ds = WaferAblationDataset(test_idx)

    generator = torch.Generator().manual_seed(SEED)

    return (
        DataLoader(
            train_ds,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            generator=generator
        ),
        DataLoader(
            val_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            generator=generator
        ),
        DataLoader(
            test_ds,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            generator=generator
        )
    )


# Verify input shape
x, y = WaferAblationDataset(train_idx[:1])[0]

print("Input representation: raw_soft_dual")
print("Input shape:", tuple(x.shape))
print("Label:", y.item())


# ===== 3. CNN backbone =====

class ResidualConvBlock(nn.Module):
    def __init__(self,c,dropout=0.1):
        super().__init__()
        self.block=nn.Sequential(
            nn.Conv2d(c,c,3,padding=1),nn.BatchNorm2d(c),nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(c,c,3,padding=1),nn.BatchNorm2d(c)
        )
        self.act=nn.ReLU(inplace=True)
    def forward(self,x):
        return self.act(x+self.block(x))

class CNNStemStrong(nn.Module):
    def __init__(self,in_channels=1,channels=32,dropout=0.1):
        super().__init__()
        self.net=nn.Sequential(
            nn.Conv2d(in_channels,channels,3,padding=1),
            nn.BatchNorm2d(channels),nn.ReLU(inplace=True),
            ResidualConvBlock(channels,dropout),
            nn.MaxPool2d(2),
            ResidualConvBlock(channels,dropout),
            nn.MaxPool2d(2),
            ResidualConvBlock(channels,dropout),
        )
    def forward(self,x):
        return self.net(x)


# ===== 4. Geometry map =====
def create_wafer_geometry_map(h,w):
    yy,xx=np.meshgrid(
        np.linspace(-1,1,h,dtype=np.float32),
        np.linspace(-1,1,w,dtype=np.float32),
        indexing="ij",
    )
    r=np.sqrt(xx**2+yy**2).astype(np.float32)
    theta=np.arctan2(yy,xx).astype(np.float32)
    return np.stack([
        np.clip(r,0,1),
        np.sin(theta).astype(np.float32),
        np.cos(theta).astype(np.float32),
        (r<=1).astype(np.float32),
    ],axis=0).astype(np.float32)

H,W=original_maps.shape[1:]
GEOM_H = H // 4
GEOM_W = W // 4

geometry_map = create_wafer_geometry_map(
    GEOM_H,
    GEOM_W
)
print(geometry_map.shape)


# ===== 5. Radical scan only =====

def inverse_permutation(order):
    return torch.argsort(order)

# === CUSTOM/NOVELTY START: RADIAL SCAN ===
def make_radial_orders(height,width,device,n_sectors=16):
    yy,xx=torch.meshgrid(
        torch.linspace(-1.,1.,height,device=device),
        torch.linspace(-1.,1.,width,device=device),
        indexing="ij",
    )
    radius=torch.sqrt(xx.square()+yy.square()).reshape(-1)
    angle=torch.remainder(torch.atan2(yy,xx).reshape(-1)+2*math.pi,2*math.pi)
    sector=torch.floor(angle/(2*math.pi)*n_sectors).long().clamp(0,n_sectors-1)

    def build(clockwise=True,outward=True):
        sector_ids=range(n_sectors) if clockwise else range(n_sectors-1,-1,-1)
        parts=[]
        for s in sector_ids:
            idx=torch.nonzero(sector==s,as_tuple=False).squeeze(1)
            if idx.numel():
                local=torch.argsort(radius[idx],descending=not outward)
                parts.append(idx[local])
        return torch.cat(parts)

    return [
        build(True,True),
        build(True,False),
        build(False,True),
        build(False,False),
    ]
# === CUSTOM/NOVELTY END: RADIAL SCAN ===

def run_ordered_mamba(tokens,order,mamba):
    inv=inverse_permutation(order)
    return mamba(tokens[:,order,:])[:,inv,:]


# ===== 6. Baseline Models =====
class DualBranchCNNOnlyClassifier(nn.Module):
    def __init__(self):
        super().__init__()

        self.raw_cnn = CNNStemStrong(1, CNN_CHANNELS, 0.1)
        self.optics_cnn = CNNStemStrong(1, CNN_CHANNELS, 0.1)

        self.fuse = nn.Sequential(
            nn.Conv2d(CNN_CHANNELS * 2, CNN_CHANNELS, 1),
            nn.BatchNorm2d(CNN_CHANNELS),
            nn.ReLU(inplace=True),
        )

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(DROPOUT),
            nn.Linear(CNN_CHANNELS, NUM_CLASSES)
        )

    def forward(self, x):
        raw = self.raw_cnn(x[:, 0:1])
        opt = self.optics_cnn(x[:, 1:2])

        f = self.fuse(torch.cat([raw, opt], dim=1))

        return self.head(f)

class DualBranchCNNStandardMambaClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.raw_cnn=CNNStemStrong(1,CNN_CHANNELS,0.1)
        self.optics_cnn=CNNStemStrong(1,CNN_CHANNELS,0.1)
        self.fuse=nn.Sequential(
            nn.Conv2d(CNN_CHANNELS*2,CNN_CHANNELS,1),
            nn.BatchNorm2d(CNN_CHANNELS),
            nn.ReLU(inplace=True),
        )
        self.proj=nn.Linear(CNN_CHANNELS,D_MODEL)
        self.mambas=nn.ModuleList([
            Mamba(d_model=D_MODEL,d_state=D_STATE,d_conv=D_CONV,expand=EXPAND)
            for _ in range(N_MAMBA_LAYERS)
        ])
        self.norms=nn.ModuleList([nn.LayerNorm(D_MODEL) for _ in range(N_MAMBA_LAYERS)])
        self.head=nn.Linear(D_MODEL,NUM_CLASSES)
        self.drop=nn.Dropout(DROPOUT)

    def fused_features(self,x):
        raw=self.raw_cnn(x[:,0:1])
        opt=self.optics_cnn(x[:,1:2])
        return self.fuse(torch.cat([raw,opt],dim=1))

    def forward(self,x):
        f=self.fused_features(x)
        t=self.proj(f.flatten(2).transpose(1,2))
        for m,n in zip(self.mambas,self.norms):
            t=t+m(n(t))
        return self.head(self.drop(t.mean(1)))


# ===== 7. Radial Mamba only =====

# === CUSTOM/NOVELTY START: RADIAL MAMBA ONLY ===
class RadialMambaLayer(nn.Module):
    def __init__(self):
        super().__init__()

        self.norm = nn.LayerNorm(D_MODEL)

        self.radial_mamba = Mamba(
            d_model=D_MODEL,
            d_state=D_STATE,
            d_conv=D_CONV,
            expand=EXPAND,
        )

        self.dropout = nn.Dropout(DROPOUT)

    def forward(
        self,
        tokens,
        feat_h,
        feat_w,
    ):
        residual = tokens

        x = self.norm(tokens)

        radial_orders = make_radial_orders(
            feat_h,
            feat_w,
            x.device,
            N_RADIAL_SECTORS,
        )

        radial_out = torch.stack(
            [
                run_ordered_mamba(
                    x,
                    order,
                    self.radial_mamba,
                )
                for order
                in radial_orders
            ],
            dim=0,
        ).mean(dim=0)

        return (
            residual+ self.dropout(radial_out)
        )
# === CUSTOM/NOVELTY END: RADIAL MAMBA ONLY ===


class DualBranchCNNRadialMambaClassifier(
    nn.Module
):
    def __init__(self):
        super().__init__()

        self.raw_cnn = CNNStemStrong(
            1,
            CNN_CHANNELS,
            0.1,
        )

        self.optics_cnn = CNNStemStrong(
            1,
            CNN_CHANNELS,
            0.1,
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(CNN_CHANNELS * 2, CNN_CHANNELS, 1),
            nn.BatchNorm2d(CNN_CHANNELS),
            nn.ReLU(inplace=True),
        )

        self.proj = nn.Linear(CNN_CHANNELS, D_MODEL)

        self.layers = nn.ModuleList(
            [
                RadialMambaLayer()
                for _ in range(
                    N_MAMBA_LAYERS
                )
            ]
        )

        self.norm = nn.LayerNorm(D_MODEL)

        self.dropout = nn.Dropout(DROPOUT)

        self.head = nn.Linear(D_MODEL,NUM_CLASSES)

    def forward(self, x):
        raw_feat = self.raw_cnn(
            x[:, 0:1]
        )

        optics_feat = self.optics_cnn(
            x[:, 1:2]
        )

        fused = self.fuse(
            torch.cat(
                [
                    raw_feat,
                    optics_feat,
                ],
                dim=1,
            )
        )

        B, C, Hf, Wf = (
            fused.shape
        )

        tokens = self.proj(
            fused
            .flatten(2)
            .transpose(1, 2)
        )

        for layer in self.layers:
            tokens = layer(
                tokens,
                Hf,
                Wf,
            )

        tokens = self.norm(tokens)

        pooled = tokens.mean(dim=1)

        return self.head(
            self.dropout(pooled)
        )


# =====8. Standard Mamba + Radial Mamba =====

# SHARED RADIAL SCANNING FUNCTION
def apply_radial_mamba(x, mamba, feat_h, feat_w):

    radial_orders = make_radial_orders(
        feat_h,
        feat_w,
        x.device,
        N_RADIAL_SECTORS,
    )

    radial_outputs = [
        run_ordered_mamba(
            x,
            order,
            mamba,
        )
        for order in radial_orders
    ]

    return torch.stack(
        radial_outputs,
        dim=0,
    ).mean(dim=0)


# SEQUENTIAL MAMBA LAYER (Used by A1 and A2)
class SequentialMambaLayer(nn.Module):

    def __init__(self, scan_type):
        super().__init__()

        if scan_type not in ("standard", "radial"):
            raise ValueError(
                f"Invalid scan type: {scan_type}"
            )

        self.scan_type = scan_type

        self.norm = nn.LayerNorm(D_MODEL)

        self.mamba = Mamba(
            d_model=D_MODEL,
            d_state=D_STATE,
            d_conv=D_CONV,
            expand=EXPAND,
        )

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, tokens, feat_h, feat_w):

        residual = tokens
        x = self.norm(tokens)

        if self.scan_type == "standard":

            out = self.mamba(x)

        else:

            out = apply_radial_mamba(
                x,
                self.mamba,
                feat_h,
                feat_w,
            )

        return residual + self.dropout(out)


# PARALLEL STANDARD + RADIAL MAMBA LAYER (Used by A3 and A4)
class StandardRadialMambaLayer(nn.Module):

    def __init__(self):
        super().__init__()

        self.norm = nn.LayerNorm(D_MODEL)

        self.standard_mamba = Mamba(
            d_model=D_MODEL,
            d_state=D_STATE,
            d_conv=D_CONV,
            expand=EXPAND,
        )

        self.radial_mamba = Mamba(
            d_model=D_MODEL,
            d_state=D_STATE,
            d_conv=D_CONV,
            expand=EXPAND,
        )

        self.fusion_gate = nn.Sequential(
            nn.Linear(D_MODEL, D_MODEL),
            nn.SiLU(),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, D_MODEL),
            nn.Sigmoid(),
        )

        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, tokens, feat_h, feat_w):

        residual = tokens
        x = self.norm(tokens)

        # Branch 1: Standard row-major scanning
        standard_out = self.standard_mamba(x)

        # Branch 2: Wafer-aware radial scanning
        radial_out = apply_radial_mamba(
            x,
            self.radial_mamba,
            feat_h,
            feat_w,
        )

        # Adaptive gated fusion
        gate = self.fusion_gate(x)

        fused = (
            (1.0 - gate) * standard_out
            + gate * radial_out
        )

        return residual + self.dropout(fused)


# SHARED DUAL-BRANCH CNN + MAMBA CLASSIFIER
class DualBranchCNNMambaAblationClassifier(nn.Module):

    def __init__(self, ablation_type):
        super().__init__()

        valid_types = (
            "sequential_standard_radial",
            "sequential_radial_standard",
            "parallel_2",
            "parallel_4",
        )

        if ablation_type not in valid_types:
            raise ValueError(
                f"Unknown ablation: {ablation_type}"
            )

        self.ablation_type = ablation_type

        # -----------------------------------------
        # Dual-Branch CNN
        # -----------------------------------------

        self.raw_cnn = CNNStemStrong(
            1,
            CNN_CHANNELS,
            0.1,
        )

        self.optics_cnn = CNNStemStrong(
            1,
            CNN_CHANNELS,
            0.1,
        )

        # -----------------------------------------
        # CNN Feature Fusion
        # -----------------------------------------

        self.fuse = nn.Sequential(
            nn.Conv2d(
                CNN_CHANNELS * 2,
                CNN_CHANNELS,
                1,
            ),
            nn.BatchNorm2d(CNN_CHANNELS),
            nn.ReLU(inplace=True),
        )

        self.proj = nn.Linear(
            CNN_CHANNELS,
            D_MODEL,
        )

        # -----------------------------------------
        # Select Mamba Architecture
        # -----------------------------------------

        if ablation_type == "sequential_standard_radial":

            # A1: Standard -> Radial
            self.layers = nn.ModuleList([
                SequentialMambaLayer("standard"),
                SequentialMambaLayer("radial"),
            ])

        elif ablation_type == "sequential_radial_standard":

            # A2: Radial -> Standard
            self.layers = nn.ModuleList([
                SequentialMambaLayer("radial"),
                SequentialMambaLayer("standard"),
            ])

        elif ablation_type == "parallel_2":

            # A3: One hybrid block = 2 Mamba modules
            self.layers = nn.ModuleList([
                StandardRadialMambaLayer(),
            ])

        elif ablation_type == "parallel_4":

            # A4: Two hybrid blocks = 4 Mamba modules
            self.layers = nn.ModuleList([
                StandardRadialMambaLayer(),
                StandardRadialMambaLayer(),
            ])

        # -----------------------------------------
        # Classification Head
        # -----------------------------------------

        self.norm = nn.LayerNorm(D_MODEL)

        self.dropout = nn.Dropout(DROPOUT)

        self.head = nn.Linear(
            D_MODEL,
            NUM_CLASSES,
        )

    def forward(self, x):

        # Raw wafer map branch
        raw_feat = self.raw_cnn(
            x[:, 0:1]
        )

        # OPTICS map branch
        optics_feat = self.optics_cnn(
            x[:, 1:2]
        )

        # CNN feature fusion
        fused = self.fuse(
            torch.cat(
                [raw_feat, optics_feat],
                dim=1,
            )
        )

        B, C, Hf, Wf = fused.shape

        # Convert 2D CNN features to 1D tokens
        tokens = self.proj(
            fused.flatten(2).transpose(1, 2)
        )

        # Run selected Mamba architecture
        for layer in self.layers:
            tokens = layer(
                tokens,
                Hf,
                Wf,
            )

        # Final normalization
        tokens = self.norm(tokens)

        # Global sequence pooling
        pooled = tokens.mean(dim=1)

        # Classification
        return self.head(
            self.dropout(pooled)
        )


# ===== 8. Sequential (Standard Mamba -> Radial Mamba) =====
class DualBranchCNNSequentialStandardRadialClassifier(
    DualBranchCNNMambaAblationClassifier
):
    def __init__(self):
        super().__init__(
            ablation_type="sequential_standard_radial"
        )

# ===== 9. Sequential (Radial Mamba -> Standard Mamba) =====
class DualBranchCNNSequentialRadialStandardClassifier(
    DualBranchCNNMambaAblationClassifier
):
    def __init__(self):
        super().__init__(
            ablation_type="sequential_radial_standard"
        )

# ===== 10. Parallel (Standard Mamba + Radial Mamba) 2 Layers =====
class DualBranchCNNParallel2MambaClassifier(
    DualBranchCNNMambaAblationClassifier
):
    def __init__(self):
        super().__init__(
            ablation_type="parallel_2"
        )

# ===== 11. Parallel (Standard Mamba + Radial Mamba) 4 Layers =====
class DualBranchCNNParallel4MambaClassifier(
    DualBranchCNNMambaAblationClassifier
):
    def __init__(self):
        super().__init__(
            ablation_type="parallel_4"
        )


# ===== 12. Standard Mamba + Radial Mamba + Geometry =====
class GeometryEncoder(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(4, D_MODEL),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(D_MODEL, D_MODEL),
            nn.SiLU(),
        )

    def forward(self, geom):
        return self.net(geom)


# === CUSTOM/NOVELTY START: STANDARD+RADIAL+GEOMETRY ===
class GeometryStandardRadialMambaLayer(
    nn.Module
):
    def __init__(self):
        super().__init__()

        self.token_norm = nn.LayerNorm(D_MODEL)

        self.standard_mamba = Mamba(
            d_model=D_MODEL,
            d_state=D_STATE,
            d_conv=D_CONV,
            expand=EXPAND,
        )

        self.radial_mamba = Mamba(
            d_model=D_MODEL,
            d_state=D_STATE,
            d_conv=D_CONV,
            expand=EXPAND,
        )

        self.fusion_gate = nn.Sequential(
          nn.Linear(D_MODEL,D_MODEL),
          nn.SiLU(),
          nn.Dropout(DROPOUT),
          nn.Linear(D_MODEL,D_MODEL),
          nn.Sigmoid(),
      )

        self.dropout = nn.Dropout(DROPOUT)

    def forward(
        self,
        tokens,
        feat_h,
        feat_w,
    ):
        residual = tokens

        x = self.token_norm(tokens)

        standard_out = (
            self.standard_mamba(x)
        )

        radial_orders = make_radial_orders(
            feat_h,
            feat_w,
            x.device,
            N_RADIAL_SECTORS,
        )

        radial_out = torch.stack(
            [
                run_ordered_mamba(
                    x,
                    order,
                    self.radial_mamba,
                )
                for order in radial_orders
            ],
            dim=0,
        ).mean(dim=0)

        gate = self.fusion_gate(x)

        fused = (
            (1.0 - gate) * standard_out + gate * radial_out
        )

        return (
            residual + self.dropout(fused)
        )
# === CUSTOM/NOVELTY END: STANDARD+RADIAL+GEOMETRY ===


class DualBranchCNNStandardRadialGeometryClassifier(
    nn.Module
):
    def __init__(self, architecture="parallel_4"):
        super().__init__()

        self.raw_cnn = CNNStemStrong(
            1,
            CNN_CHANNELS,
            0.1,
        )

        self.optics_cnn = CNNStemStrong(
            1,
            CNN_CHANNELS,
            0.1,
        )

        self.geom_encoder = GeometryEncoder()

        self.geom_scale = nn.Parameter(
            torch.tensor(0.08)
        )

        self.fuse = nn.Sequential(
            nn.Conv2d(CNN_CHANNELS * 2, CNN_CHANNELS, 1),
            nn.BatchNorm2d(CNN_CHANNELS),
            nn.ReLU(inplace=True),
        )

        self.proj = nn.Linear(CNN_CHANNELS, D_MODEL)

        if architecture == "sequential_standard_radial":
            self.layers = nn.ModuleList([SequentialMambaLayer("standard"), SequentialMambaLayer("radial")])
        elif architecture == "sequential_radial_standard":
            self.layers = nn.ModuleList([SequentialMambaLayer("radial"), SequentialMambaLayer("standard")])
        elif architecture == "parallel_2":
            self.layers = nn.ModuleList([GeometryStandardRadialMambaLayer()])
        elif architecture == "parallel_4":
            self.layers = nn.ModuleList([GeometryStandardRadialMambaLayer() for _ in range(2)])
        else:
            raise ValueError(f"Unknown geometry architecture: {architecture}")

        self.norm = nn.LayerNorm(D_MODEL)

        self.dropout = nn.Dropout(DROPOUT)

        self.head = nn.Linear(D_MODEL, NUM_CLASSES)

        self.register_buffer(
            "geometry_map",
            torch.tensor(
                geometry_map,
                dtype=torch.float32,
            ),
        )

    def make_geometry_tokens(
        self,
        feat_h,
        feat_w,
        batch_size,
    ):
        assert self.geometry_map.shape[-2:] == (feat_h, feat_w), (
            f"Geometry size {self.geometry_map.shape[-2:]} "
            f"does not match CNN feature size {(feat_h, feat_w)}"
        )

        geom = self.geometry_map.unsqueeze(0)

        geom = geom.expand(
            batch_size,
            -1,
            -1,
            -1
        )

        geom_tokens = geom.flatten(2).transpose(1, 2)

        return geom_tokens

    def forward(self, x):
        raw_feat = self.raw_cnn(
            x[:, 0:1]
        )

        optics_feat = self.optics_cnn(
            x[:, 1:2]
        )

        fused = self.fuse(
            torch.cat(
                [
                    raw_feat,
                    optics_feat,
                ],
                dim=1,
            )
        )

        B, C, Hf, Wf = (
            fused.shape
        )

        tokens = self.proj(
            fused
            .flatten(2)
            .transpose(1, 2)
        )

        geom_tokens = (
            self.make_geometry_tokens(
                Hf,
                Wf,
                B,
            )
        )

        geom_embed = self.geom_encoder(
            geom_tokens
        )

        tokens = (
            tokens + self.geom_scale * geom_embed
        )

        for layer in self.layers:
            tokens = layer(
                tokens,
                Hf,
                Wf,
            )

        tokens = self.norm(
            tokens
        )

        mask = geom_tokens[..., 3:4]

        pooled = (
            tokens * mask
        ).sum(dim=1) / (mask.sum(dim=1) + 1e-6)

        return self.head(
            self.dropout(
                pooled
            )
        )


# ===== 13. Builders and sanity checks =====
def build_dual_cnn():
    return DualBranchCNNOnlyClassifier()

def build_dual_mamba():
    return DualBranchCNNStandardMambaClassifier()

def build_dual_radial():
    return DualBranchCNNRadialMambaClassifier()

def build_sequential_standard_radial():
    return DualBranchCNNSequentialStandardRadialClassifier()

def build_sequential_radial_standard():
    return DualBranchCNNSequentialRadialStandardClassifier()

def build_parallel_2():
    return DualBranchCNNParallel2MambaClassifier()

def build_parallel_4():
    return DualBranchCNNParallel4MambaClassifier()

def build_standard_radial_geometry():
    return DualBranchCNNStandardRadialGeometryClassifier("parallel_4")

def build_geometry_standard_radial():
    return DualBranchCNNStandardRadialGeometryClassifier("sequential_standard_radial")

def build_geometry_radial_standard():
    return DualBranchCNNStandardRadialGeometryClassifier("sequential_radial_standard")

def build_geometry_parallel_2():
    return DualBranchCNNStandardRadialGeometryClassifier("parallel_2")

def build_geometry_parallel_4():
    return DualBranchCNNStandardRadialGeometryClassifier("parallel_4")




# ===== 14. Training and evaluation =====
import os
import re
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.preprocessing import label_binarize
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


train_counts=np.bincount(labels[train_idx],minlength=NUM_CLASSES)
class_weights=train_counts.sum()/(NUM_CLASSES*np.maximum(train_counts,1))
class_weights=torch.tensor(class_weights,dtype=torch.float32,device=DEVICE)
ALL_CLASS_IDS=np.arange(NUM_CLASSES)

SAVE_DIR="best_models"
os.makedirs(SAVE_DIR,exist_ok=True)

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def calculate_metrics(targets,preds):
    acc=accuracy_score(targets,preds)
    precision=precision_score(
        targets,preds,labels=ALL_CLASS_IDS,
        average="macro",zero_division=0
    )
    recall=recall_score(
        targets,preds,labels=ALL_CLASS_IDS,
        average="macro",zero_division=0
    )
    f1=f1_score(
        targets,preds,labels=ALL_CLASS_IDS,
        average="macro",zero_division=0
    )
    return acc,precision,recall,f1

def calculate_roc_auc(targets, probs):
    targets=np.asarray(targets)
    probs=np.asarray(probs)

    y_binary=label_binarize(
        targets,
        classes=ALL_CLASS_IDS
    )

    # Macro OvR AUC across evaluable classes
    class_aucs=[]

    for i in range(NUM_CLASSES):
        y_true=y_binary[:,i]

        if len(np.unique(y_true))<2:
            continue

        class_auc=roc_auc_score(
            y_true,probs[:,i]
        )
        class_aucs.append(class_auc)

    macro_auc=(
        float(np.mean(class_aucs))
        if class_aucs else np.nan
    )

    # Micro-average ROC-AUC
    micro_auc=roc_auc_score(
        y_binary.ravel(),
        probs.ravel()
    ) if len(np.unique(y_binary.ravel()))==2 else np.nan

    return macro_auc,micro_auc

def plot_roc_curve(targets, probs, title, save_path):

    y_binary = label_binarize(
        targets,
        classes=np.arange(NUM_CLASSES)
    )

    fpr, tpr, _ = roc_curve(
        y_binary.ravel(),
        probs.ravel()
    )

    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(8, 6))

    plt.plot(
        fpr,
        tpr,
        linewidth=2,
        label=f"Micro-average ROC (AUC={roc_auc:.4f})"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="gray",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve - {title}")

    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)

    plt.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print(f"ROC curve saved to: {save_path}")

def train_one_epoch(model,loader,optimizer,criterion,scaler):
    model.train()
    total=0.0
    preds,targets=[],[]

    for x,y in loader:
        x=x.to(DEVICE,non_blocking=True)
        y=y.to(DEVICE,non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast("cuda",enabled=USE_AMP):
            logits=model(x)
            loss=criterion(logits,y)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total+=loss.item()*x.size(0)
        preds.extend(logits.argmax(1).detach().cpu().numpy())
        targets.extend(y.detach().cpu().numpy())

    acc,precision,recall,f1=calculate_metrics(targets,preds)

    return (
        total/len(loader.dataset),
        acc,precision,recall,f1
    )

@torch.no_grad()
def evaluate(model,loader,criterion):
    model.eval()
    total=0.0
    preds,targets,probs=[],[],[]

    for x,y in loader:
        x=x.to(DEVICE,non_blocking=True)
        y=y.to(DEVICE,non_blocking=True)

        with torch.amp.autocast("cuda",enabled=USE_AMP):
            logits=model(x)
            loss=criterion(logits,y)

        probabilities=torch.softmax(
            logits.float(),dim=1
        )

        total+=loss.item()*x.size(0)

        preds.extend(
            logits.argmax(1).cpu().numpy()
        )
        targets.extend(
            y.cpu().numpy()
        )
        probs.extend(
            probabilities.cpu().numpy()
        )

    preds=np.asarray(preds)
    targets=np.asarray(targets)
    probs=np.asarray(probs)

    acc,precision,recall,f1=calculate_metrics(
        targets,preds
    )

    macro_auc,micro_auc=calculate_roc_auc(
        targets,probs
    )

    return (
        total/len(loader.dataset),
        acc,precision,recall,f1,
        macro_auc,micro_auc,
        preds,targets,probs
    )


def run_experiment(number,name,model_builder,mode,evaluate_test=True,config=None):
    print("\n"+"="*100)
    print(f"EXPERIMENT {number}: {name}")
    print("="*100)

    set_seed(SEED)
    model=model_builder().to(DEVICE)
    scaler=torch.amp.GradScaler("cuda",enabled=USE_AMP)

    train_loader,val_loader,test_loader=make_loaders()

    optimizer=torch.optim.AdamW(
        model.parameters(),lr=LR,weight_decay=WEIGHT_DECAY
    )
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,T_max=EPOCHS
    )
    criterion=nn.CrossEntropyLoss(weight=class_weights)

    best_f1=-1.0
    best_epoch=0
    best_state=None
    best_val_metrics={}
    wait=0

    safe_name=re.sub(r"[^a-zA-Z0-9_-]+","_",str(name))
    save_path=os.path.join(
        SAVE_DIR,f"exp_{number}_{safe_name}_best.pth"
    )

    start=time.time()

    history={
        "train_loss":[],
        "train_acc":[],
        "train_precision":[],
        "train_recall":[],
        "train_f1":[],

        "val_loss":[],
        "val_acc":[],
        "val_precision":[],
        "val_recall":[],
        "val_f1":[],
        "val_macro_auc":[],
        "val_micro_auc":[]
    }

    for epoch in range(1,EPOCHS+1):

        tr_loss,tr_acc,tr_precision,tr_recall,tr_f1=train_one_epoch(
            model,train_loader,optimizer,criterion,scaler
        )

        (
        va_loss,va_acc,va_precision,va_recall,va_f1,va_macro_auc,va_micro_auc,_,_,_)=evaluate(
            model,val_loader,criterion
        )

        scheduler.step()

        for k,v in [
            ("train_loss",tr_loss),
            ("train_acc",tr_acc),
            ("train_precision",tr_precision),
            ("train_recall",tr_recall),
            ("train_f1",tr_f1),
            ("val_loss",va_loss),
            ("val_acc",va_acc),
            ("val_precision",va_precision),
            ("val_recall",va_recall),
            ("val_f1",va_f1),
            ("val_macro_auc",va_macro_auc),
            ("val_micro_auc",va_micro_auc)
        ]:
            history[k].append(v)

        print(
            f"Epoch {epoch:02d} | "
            f"Train: Acc={tr_acc:.4f} "
            f"P={tr_precision:.4f} "
            f"R={tr_recall:.4f} "
            f"F1={tr_f1:.4f} | "
            f"Val: Acc={va_acc:.4f} "
            f"P={va_precision:.4f} "
            f"R={va_recall:.4f} "
            f"F1={va_f1:.4f} "
            f"Macro AUC={va_macro_auc:.4f} "
            f"Micro AUC={va_micro_auc:.4f}"
        )

        # Save best model based on validation Macro F1
        if va_f1>best_f1:
            best_f1=va_f1
            best_epoch=epoch

            best_state={
                k:v.detach().cpu().clone()
                for k,v in model.state_dict().items()
            }

            best_val_metrics={
                "val_loss":va_loss,
                "val_acc":va_acc,
                "val_precision":va_precision,
                "val_recall":va_recall,
                "val_f1":va_f1,
                "val_macro_auc":va_macro_auc,
                "val_micro_auc":va_micro_auc
            }

            torch.save({
                "experiment":number,
                "name":name,
                "mode":mode,
                "seed":SEED,
                "config":dict(config) if config is not None else None,
                "epoch":best_epoch,
                "model_state_dict":best_state,
                "val_metrics":best_val_metrics
            },save_path)

            print(f"  Best model updated (Val F1={best_f1:.4f})")
            wait=0

        else:
            wait+=1

        if wait>=PATIENCE:
            print("Early stopping.")
            break

    # Restore best validation model
    if best_state is not None:
        model.load_state_dict(best_state)

    print(f"\nBest Epoch: {best_epoch}")
    print(f"Best Validation Macro F1: {best_f1:.4f}")
    print(f"Model saved to: {save_path}")

    te_loss=te_acc=te_precision=te_recall=te_f1=None
    te_macro_auc=te_micro_auc=None
    preds=targets=probs=None
    roc_path=None

    if evaluate_test:
        (
            te_loss,te_acc,te_precision,te_recall,te_f1,
            te_macro_auc,te_micro_auc,preds,targets,probs
        )=evaluate(model,test_loader,criterion)

        print("\nFINAL TEST RESULTS")
        print(f"Accuracy       : {te_acc:.4f}")
        print(f"Macro Precision: {te_precision:.4f}")
        print(f"Macro Recall   : {te_recall:.4f}")
        print(f"Macro F1       : {te_f1:.4f}")
        print(f"Macro ROC-AUC  : {te_macro_auc:.4f}")
        print(f"Micro ROC-AUC  : {te_micro_auc:.4f}")

        roc_path=os.path.join(
            SAVE_DIR,f"exp_{number}_{safe_name}_roc.png"
        )

        plot_roc_curve(
            targets,probs,
            title=name,
            save_path=roc_path
        )

    # Outside if evaluate_test
    duration_min=(time.time()-start)/60
    params=count_parameters(model)

    model=model.cpu()

    return {
        "experiment":number,
        "name":name,
        "mode":mode,
        "seed":SEED,
        "config":dict(config) if config is not None else None,
        "params":params,

        "best_epoch":best_epoch,
        **best_val_metrics,

        "test_loss":te_loss,
        "test_acc":te_acc,
        "test_precision":te_precision,
        "test_recall":te_recall,
        "test_f1":te_f1,
        "test_macro_auc":te_macro_auc,
        "test_micro_auc":te_micro_auc,

        "test_preds":preds,
        "test_targets":targets,
        "test_probs":probs,

        "history":history,
        "time_min":duration_min,
        "model_path":save_path,
        "roc_path":roc_path,
        "model":model
    }

# ===== 15. Kaggle =====

import gc
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score,
)

# ============================================================
# 1. SETTINGS - CHANGE SEED HERE ONLY
# ============================================================

BEST_CONFIG_DIR = Path(
    "/kaggle/input/datasets/kohzhiling/random-search-results"
)

OUTPUT_ROOT = Path(
    "/kaggle/working/stage2_best_config_evaluation"
)

SEED_DIR = OUTPUT_ROOT / f"seed_{SEED}"
CHECKPOINT_DIR = SEED_DIR / "checkpoints"
DETAILS_DIR = SEED_DIR / "details"

CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
DETAILS_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = SEED_DIR / f"results_seed_{SEED}.csv"
RESULTS_JSON = SEED_DIR / f"results_seed_{SEED}.json"


# ============================================================
# 2. ALL 11 ARCHITECTURES
# ============================================================

BUILDERS = {
    "dual_cnn": build_dual_cnn,

    "dual_mamba": build_dual_mamba,

    "radial": build_dual_radial,

    "sequential_standard_radial":
        build_sequential_standard_radial,

    "sequential_radial_standard":
        build_sequential_radial_standard,

    "parallel_2": build_parallel_2,

    "parallel_4": build_parallel_4,

    "geometry_standard_radial":
        build_geometry_standard_radial,

    "geometry_radial_standard":
        build_geometry_radial_standard,

    "geometry_parallel_2":
        build_geometry_parallel_2,

    "geometry_parallel_4":
        build_geometry_parallel_4,
}


# ============================================================
# 4. LOAD ALL STAGE 1 BEST CONFIGURATIONS
# ============================================================

def load_best_configurations():

    if not BEST_CONFIG_DIR.exists():
        raise FileNotFoundError(
            f"Best configuration directory not found: "
            f"{BEST_CONFIG_DIR}\n"
            "Please update BEST_CONFIG_DIR in SETTINGS."
        )

    json_files = sorted(
        BEST_CONFIG_DIR.rglob("best_configuration*.json")
    )

    if not json_files:
        raise FileNotFoundError(
            f"No best_configuration JSON files found "
            f"under {BEST_CONFIG_DIR}"
        )

    configurations = {}

    for json_path in json_files:

        with open(
            json_path, "r", encoding="utf-8"
        ) as f:
            record = json.load(f)

        architecture = record.get("architecture")

        if architecture not in BUILDERS:
            print(
                f"Skipping unknown architecture: "
                f"{architecture}"
            )
            continue

        if architecture in configurations:
            raise ValueError(
                f"Duplicate best configuration for "
                f"{architecture}.\n"
                f"Please keep only one JSON per architecture."
            )

        if "best_config" not in record:
            raise ValueError(
                f"Missing best_config in {json_path}"
            )

        configurations[architecture] = record

        print(
            f"Loaded: {architecture} "
            f"(best trial {record.get('best_trial')})"
        )

    missing = [
        architecture
        for architecture in BUILDERS
        if architecture not in configurations
    ]

    if missing:
        raise RuntimeError(
            "Missing best configurations for:\n"
            + "\n".join(missing)
        )

    print(
        f"\nSuccessfully loaded "
        f"{len(configurations)}/11 configurations."
    )

    return configurations


# ============================================================
# 5. APPLY ARCHITECTURE-SPECIFIC HYPERPARAMETERS
# ============================================================

def apply_config(config):
    global N_RADIAL_SECTORS
    global CNN_CHANNELS
    global D_MODEL
    global DROPOUT
    global LR

    N_RADIAL_SECTORS = 4
    CNN_CHANNELS = 32
    D_MODEL = 64
    DROPOUT = 0.25
    LR = 5e-4

    for key, value in config.items():
        if key == "N_RADIAL_SECTORS":
            N_RADIAL_SECTORS = int(value)
        elif key == "CNN_CHANNELS":
            CNN_CHANNELS = int(value)
        elif key == "D_MODEL":
            D_MODEL = int(value)
        elif key == "DROPOUT":
            DROPOUT = float(value)
        elif key == "LR":
            LR = float(value)
        else:
            raise ValueError(f"Unexpected hyperparameter: {key}")

    return {
        "N_RADIAL_SECTORS": N_RADIAL_SECTORS,
        "CNN_CHANNELS": CNN_CHANNELS,
        "D_MODEL": D_MODEL,
        "DROPOUT": DROPOUT,
        "LR": LR,
    }


# ============================================================
# 6. SAVE RESULTS AFTER EACH EXPERIMENT
# ============================================================

def save_results(records):

    df = pd.DataFrame(records)

    temp_csv = RESULTS_CSV.with_suffix(".csv.tmp")

    df.to_csv(
        temp_csv,
        index=False
    )

    os.replace(
        temp_csv,
        RESULTS_CSV
    )

    temp_json = RESULTS_JSON.with_suffix(".json.tmp")

    with open(
        temp_json, "w", encoding="utf-8"
    ) as f:
        json.dump(
            records,
            f,
            indent=2,
            default=str
        )

    os.replace(
        temp_json,
        RESULTS_JSON
    )


# ============================================================
# 7. RUN ALL 11 EXPERIMENTS
# ============================================================

def run_stage2_all_architectures():

    global SAVE_DIR

    configurations = load_best_configurations()

    # Set the same seed for all 11 architectures.
    # The original run_experiment() also resets the
    # seed before initializing each model.

    set_seed(SEED)

    SAVE_DIR = str(CHECKPOINT_DIR)

    print("\n" + "=" * 90)
    print("STAGE 2: BEST HYPERPARAMETER EVALUATION")
    print("=" * 90)
    print("Training seed:", SEED)
    print("Architectures:", len(BUILDERS))
    print("Epochs:", EPOCHS)
    print("Patience:", PATIENCE)
    print("Batch size:", BATCH_SIZE)
    print("Device:", DEVICE)
    print("Test evaluation: ENABLED")
    print("Output:", SEED_DIR)
    print("=" * 90)

    # Resume completed architectures when rerunning
    # the same seed.

    if RESULTS_CSV.exists():

        existing = pd.read_csv(RESULTS_CSV)

        records = existing.to_dict("records")

        print(
            f"Found {len(records)} completed "
            f"experiment records."
        )

    else:
        records = []

    completed = {
        str(record["architecture"])
        for record in records
    }

    for number, (architecture, builder) in enumerate(
        BUILDERS.items(),
        start=1
    ):

        if architecture in completed:
            print(
                f"\nSkipping completed: {architecture}"
            )
            continue

        best_record = configurations[architecture]

        best_config = best_record["best_config"]

        full_config = apply_config(best_config)

        # Ensure each architecture starts with the
        # same specified random seed.

        set_seed(SEED)

        print("\n" + "=" * 90)
        print(
            f"EXPERIMENT {number}/11: {architecture}"
        )
        print("=" * 90)

        print("Seed:", SEED)

        print(
            "Stage 1 best trial:",
            best_record.get("best_trial")
        )

        print(
            "Stage 1 validation Macro-F1:",
            best_record.get("validation_macro_f1")
        )

        print("Best hyperparameters:")

        print(
            json.dumps(
                best_config,
                indent=2
            )
        )

        # ------------------------------------------------
        # Train model from scratch using original function
        # ------------------------------------------------
        #
        # Original run_experiment() performs:
        #
        # - Fresh model initialization
        # - AdamW training
        # - CosineAnnealingLR scheduling
        # - Validation every epoch
        # - Best checkpoint by validation Macro-F1
        # - Early stopping
        # - Restoring best validation model
        # - Final test evaluation
        # - ROC curve generation
        #
        # No Stage 1 checkpoint is loaded.
        # ------------------------------------------------

        result = run_experiment(
            number=number,
            name=architecture,
            model_builder=builder,
            mode="stage2_best_config",
            evaluate_test=True,
            config=best_config
        )

        # ------------------------------------------------
        # Additional test metrics and output files
        # ------------------------------------------------

        test_preds = np.asarray(
            result["test_preds"]
        )

        test_targets = np.asarray(
            result["test_targets"]
        )

        test_probs = np.asarray(
            result["test_probs"]
        )

        weighted_f1 = f1_score(
            test_targets,
            test_preds,
            labels=ALL_CLASS_IDS,
            average="weighted",
            zero_division=0
        )

        cm = confusion_matrix(
            test_targets,
            test_preds,
            labels=ALL_CLASS_IDS
        )

        confusion_path = (
            DETAILS_DIR /
            f"{architecture}_confusion_matrix.csv"
        )

        pd.DataFrame(
            cm,
            index=ALL_CLASS_IDS,
            columns=ALL_CLASS_IDS
        ).to_csv(confusion_path)

        report = classification_report(
            test_targets,
            test_preds,
            labels=ALL_CLASS_IDS,
            output_dict=True,
            zero_division=0
        )

        report_path = (
            DETAILS_DIR /
            f"{architecture}_classification_report.csv"
        )

        pd.DataFrame(report).transpose().to_csv(
            report_path
        )

        predictions_path = (
            DETAILS_DIR /
            f"{architecture}_test_predictions.csv"
        )

        predictions_df = pd.DataFrame({
            "true_label": test_targets,
            "predicted_label": test_preds,
        })

        for class_id in range(NUM_CLASSES):
            predictions_df[
                f"prob_class_{class_id}"
            ] = test_probs[:, class_id]

        predictions_df.to_csv(
            predictions_path,
            index=False
        )

        history_path = (
            DETAILS_DIR /
            f"{architecture}_training_history.csv"
        )

        pd.DataFrame(
            result["history"]
        ).to_csv(
            history_path,
            index=False
        )

        # ------------------------------------------------
        # Summary record
        # ------------------------------------------------

        record = {
            "experiment": number,
            "architecture": architecture,
            "seed": SEED,

            "stage1_best_trial":
                best_record.get("best_trial"),

            "stage1_validation_f1":
                best_record.get("validation_macro_f1"),

            "N_RADIAL_SECTORS":
                full_config["N_RADIAL_SECTORS"],

            "CNN_CHANNELS":
                full_config["CNN_CHANNELS"],

            "D_MODEL":
                full_config["D_MODEL"],

            "DROPOUT":
                full_config["DROPOUT"],

            "LR":
                full_config["LR"],

            "params":
                result["params"],

            "best_epoch":
                result["best_epoch"],

            "val_loss":
                result["val_loss"],

            "val_acc":
                result["val_acc"],

            "val_precision":
                result["val_precision"],

            "val_recall":
                result["val_recall"],

            "val_f1":
                result["val_f1"],

            "val_macro_auc":
                result["val_macro_auc"],

            "val_micro_auc":
                result["val_micro_auc"],

            "test_loss":
                result["test_loss"],

            "test_acc":
                result["test_acc"],

            "test_precision":
                result["test_precision"],

            "test_recall":
                result["test_recall"],

            "test_f1":
                result["test_f1"],

            "test_weighted_f1":
                weighted_f1,

            "test_macro_auc":
                result["test_macro_auc"],

            "test_micro_auc":
                result["test_micro_auc"],

            "time_min":
                result["time_min"],

            "model_path":
                result["model_path"],

            "roc_path":
                result["roc_path"],

            "confusion_matrix_path":
                str(confusion_path),

            "classification_report_path":
                str(report_path),

            "predictions_path":
                str(predictions_path),

            "history_path":
                str(history_path),
        }

        records.append(record)

        save_results(records)

        print("\n" + "-" * 70)
        print(
            f"COMPLETED: {architecture} | "
            f"Seed: {SEED}"
        )
        print("-" * 70)

        print(
            f"Validation Macro-F1: "
            f"{result['val_f1']:.6f}"
        )

        print(
            f"Test Accuracy:       "
            f"{result['test_acc']:.6f}"
        )

        print(
            f"Test Macro-Precision:"
            f" {result['test_precision']:.6f}"
        )

        print(
            f"Test Macro-Recall:   "
            f"{result['test_recall']:.6f}"
        )

        print(
            f"Test Macro-F1:       "
            f"{result['test_f1']:.6f}"
        )

        print(
            f"Test Weighted-F1:    "
            f"{weighted_f1:.6f}"
        )

        print(
            f"Test Macro ROC-AUC:  "
            f"{result['test_macro_auc']:.6f}"
        )

        print(
            f"Test Micro ROC-AUC:  "
            f"{result['test_micro_auc']:.6f}"
        )

        print(
            f"Time: "
            f"{result['time_min']:.2f} minutes"
        )

        print(
            f"Progress: {len(records)}/11"
        )

        print(
            f"Saved: {RESULTS_CSV}"
        )

        # ------------------------------------------------
        # Free GPU memory before next architecture
        # ------------------------------------------------

        del result
        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ====================================================
    # FINAL SUMMARY
    # ====================================================

    summary_df = pd.read_csv(RESULTS_CSV)

    summary_df = summary_df.sort_values(
        "experiment"
    )

    print("\n" + "=" * 90)
    print("STAGE 2 COMPLETED")
    print("=" * 90)

    print("Seed:", SEED)

    print(
        "Completed architectures:",
        len(summary_df),
        "/11"
    )

    display_columns = [
        "architecture",
        "best_epoch",
        "val_f1",
        "test_acc",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_weighted_f1",
        "test_macro_auc",
        "time_min",
    ]

    print(
        summary_df[
            display_columns
        ].to_string(index=False)
    )

    print("\nResults saved to:")
    print(RESULTS_CSV)

    print("\nCheckpoint directory:")
    print(CHECKPOINT_DIR)

    print("\nDetailed results directory:")
    print(DETAILS_DIR)

    return summary_df


# ============================================================
# 8. START ALL 11 EXPERIMENTS
# ============================================================

if __name__ == "__main__":

    stage2_results = run_stage2_all_architectures()
