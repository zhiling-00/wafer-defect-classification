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

try:
    from mamba_ssm import Mamba
except ImportError:
    Mamba = None

SEED = 42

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


BATCH_SIZE=32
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

        if architecture != "parallel_4":
            raise ValueError("Only geometry_parallel_4 is supported")
        self.layers = nn.ModuleList([
            GeometryStandardRadialMambaLayer() for _ in range(2)
        ])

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


# ===== Proposed model builder: geometry_parallel_4 only =====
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

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(x)
            loss = criterion(logits, y)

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

        with torch.cuda.amp.autocast(enabled=USE_AMP):
            logits = model(x)
            loss = criterion(logits, y)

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
    scaler = torch.cuda.amp.GradScaler(enabled=USE_AMP)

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


# ===== 15. Seven-architecture random search =====

import argparse
import gc
import os
import traceback

try:
    import timm
except ImportError:
    timm = None

try:
    from torchvision.models.detection import fasterrcnn_resnet50_fpn
except ImportError:
    fasterrcnn_resnet50_fpn = None

SEARCH_SEED = 100
TRAIN_SEED = 42
N_TRIALS = 20

SELECTED_ARCHITECTURES = [
    "proposed", "vit", "resnet", "faster_rcnn", "efficientdet", "vim_tiny"，"swin"
]

SEARCH_ROOT = Path("/kaggle/working/stage1_seven_model_search")
SEARCH_ROOT.mkdir(parents=True, exist_ok=True)
EPOCHS = 20
PATIENCE = 4
BATCH_SIZE = 32  

class TimmClassificationAdapter(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        if timm is None:
            raise ImportError("Install timm: pip install timm")
        # Training from scratch
        self.net = timm.create_model(model_name, pretrained=False,
                                     in_chans=2, num_classes=NUM_CLASSES,drop_rate=DROPOUT)

    def forward(self, x):
        return self.net(x)

class FasterRCNNBackboneClassifier(nn.Module):
    """Classification head on the ResNet50-FPN backbone of Faster R-CNN.
    No RPN/ROI heads are trained because there are no detection annotations.
    """
    def __init__(self):
        super().__init__()
        if fasterrcnn_resnet50_fpn is None:
            raise ImportError("Install a compatible torchvision")
        detector = fasterrcnn_resnet50_fpn(weights=None, weights_backbone=None)
        self.backbone = detector.backbone
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(DROPOUT), nn.Linear(256, NUM_CLASSES))
        del detector

    def forward(self, x):
        # Deterministic conversion from two channels to three, without dropping input.
        x = torch.cat([x, x.mean(dim=1, keepdim=True)], dim=1)
        features = self.backbone(x)
        return self.head(features["0"])

class EfficientDetBackboneClassifier(nn.Module):
    """EfficientNet backbone (used by EfficientDet) with a classification head.
    This is NOT full EfficientDet/BiFPN detection and must be labeled accordingly.
    """
    def __init__(self):
        super().__init__()
        if timm is None:
            raise ImportError("Install timm: pip install timm")
        self.net = timm.create_model("efficientnet_b0", pretrained=False,
                                     in_chans=2, num_classes=NUM_CLASSES,
                                     drop_rate=DROPOUT)

    def forward(self, x):
        return self.net(x)


class VimTinyWaferClassifier(nn.Module):
    """
    Official HUST-VL Vision Mamba Tiny, adapted for
    38-class wafer defect classification.

    Uses original 2-channel wafer inputs.
    Trained from scratch, without pretrained weights.
    """

    def __init__(self):
        super().__init__()

        import sys
        from pathlib import Path

        vim_dir = Path("/kaggle/input/datasets/wenqikoh/vim-model/Vim-main/vim")
        if not (vim_dir / "models_mamba.py").is_file():
            raise FileNotFoundError(
                f"Official Vim source not found: {vim_dir}"
            )

        if str(vim_dir) not in sys.path:
            sys.path.insert(0, str(vim_dir))

        from models_mamba import (
            vim_tiny_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2
        )

        self.net = (
            vim_tiny_patch16_224_bimambav2_final_pool_mean_abs_pos_embed_with_midclstok_div2(
                pretrained=False,
                channels=2,
                num_classes=NUM_CLASSES,
                drop_rate=DROPOUT
            )
        )

    def forward(self, x):
        x = F.interpolate(
            x,
            size=(224, 224),
            mode="bilinear",
            align_corners=False
        )
        return self.net(x)


MODEL_NAMES = {
    "vit": "vit_tiny_patch16_224",
    "swin": "swin_tiny_patch4_window7_224",
    "resnet": "resnet50",
}

def build_model(architecture):
    if architecture == "proposed":
        return build_geometry_parallel_4()
    if architecture == "vim_tiny":
        return VimTinyWaferClassifier()
    if architecture == "faster_rcnn":
        return FasterRCNNBackboneClassifier()
    if architecture == "efficientdet":
        return EfficientDetBackboneClassifier()
    return TimmClassificationAdapter(MODEL_NAMES[architecture])


# Timm ViT/Swin/BEiT configurations are defined at 224x224
class ResizeForArchitecture(nn.Module):
    def __init__(self, model, architecture):
        super().__init__()
        self.model = model
        self.architecture = architecture

    def forward(self, x):
        if self.architecture in ("vit", "swin"):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        return self.model(x)

SPACE = {
    "LR": [1e-4, 2e-4, 5e-4], 
    "WEIGHT_DECAY": [1e-5, 1e-4, 1e-3], 
    "DROPOUT": [0.1, 0.2, 0.3],
    "CNN_CHANNELS": [32, 48, 64],
    "D_MODEL": [64, 96, 128],
    "N_RADIAL_SECTORS": [4, 8, 12, 16],
}
COMMON_PARAMS = ["LR", "WEIGHT_DECAY", "DROPOUT"]

ARCH_PARAMS = {
    a: COMMON_PARAMS.copy()
    for a in SELECTED_ARCHITECTURES
}

if "proposed" in ARCH_PARAMS:
    ARCH_PARAMS["proposed"] += [
        "CNN_CHANNELS",
        "D_MODEL",
        "N_RADIAL_SECTORS"
    ]
    
BASE_CONFIG = {
    "LR": 5e-4, "WEIGHT_DECAY": 1e-4, "DROPOUT": 0.25,
    "CNN_CHANNELS": 32, "D_MODEL": 64, "N_RADIAL_SECTORS": 4,
}

def sample_config(rng, architecture):
    return {key: (int(v) if key in ("CNN_CHANNELS", "D_MODEL", "N_RADIAL_SECTORS")
                  else float(v))
            for key in ARCH_PARAMS[architecture]
            for v in [rng.choice(SPACE[key])]}

def apply_config(config):
    global LR, WEIGHT_DECAY, DROPOUT, CNN_CHANNELS, D_MODEL, N_RADIAL_SECTORS
    full = {**BASE_CONFIG, **config}
    LR = float(full["LR"])
    WEIGHT_DECAY = float(full["WEIGHT_DECAY"])
    DROPOUT = float(full["DROPOUT"])
    CNN_CHANNELS = int(full["CNN_CHANNELS"])
    D_MODEL = int(full["D_MODEL"])
    N_RADIAL_SECTORS = int(full["N_RADIAL_SECTORS"])

def atomic_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    os.replace(tmp, path)

def trial_plan(architecture, directory):
    path = directory / "trial_plan.json"
    if path.exists():
        plan = json.loads(path.read_text())
        if (plan["architecture"] != architecture or plan["n_trials"] != N_TRIALS
            or plan["search_seed"] != SEARCH_SEED or plan["train_seed"] != TRAIN_SEED
            or plan["active_parameters"] != ARCH_PARAMS[architecture]):
            raise ValueError(f"Existing plan incompatible: {path}. Use a new output directory.")
        return plan["trials"]
    rng = np.random.default_rng(SEARCH_SEED)
    trials, seen = [], set()
    max_unique = math.prod(len(SPACE[k]) for k in ARCH_PARAMS[architecture])
    if N_TRIALS > max_unique:
        raise ValueError(f"Only {max_unique} unique configurations for {architecture}")
    while len(trials) < N_TRIALS:
        config = sample_config(rng, architecture)
        signature = json.dumps(config, sort_keys=True)
        if signature not in seen:
            seen.add(signature)
            trials.append({"trial": len(trials) + 1, "config": config})
    atomic_json(path, {"architecture": architecture, "n_trials": N_TRIALS,
                       "search_seed": SEARCH_SEED, "train_seed": TRAIN_SEED,
                       "active_parameters": ARCH_PARAMS[architecture], "trials": trials})
    return trials

def search_architecture(architecture):
    global SEED, SAVE_DIR
    directory = SEARCH_ROOT / architecture
    directory.mkdir(parents=True, exist_ok=True)
    SAVE_DIR = str(directory / "checkpoints")
    os.makedirs(SAVE_DIR, exist_ok=True)
    csv_path = directory / "search_results.csv"
    best_path = directory / "best_configuration.json"
    trials = trial_plan(architecture, directory)
    records = pd.read_csv(csv_path).to_dict("records") if csv_path.exists() else []
    done = {int(r["trial"]) for r in records}
    print(f"\n=== {architecture}: {len(done)}/{N_TRIALS} complete ===")
    for trial in trials:
        trial_id = trial["trial"]
        if trial_id in done:
            continue
        config = trial["config"]
        apply_config(config)
        SEED = TRAIN_SEED
        set_seed(TRAIN_SEED)
        print(f"\n{architecture} trial {trial_id}/{N_TRIALS}: {config}")
        # Wrapper resizes only the models whose fixed patch/window geometry needs it.
        def builder():
            return ResizeForArchitecture(build_model(architecture), architecture)
        try:
            result = run_experiment(
                number=trial_id, name=f"{architecture}_trial_{trial_id:02d}",
                model_builder=builder, mode=f"stage1_{architecture}",
                evaluate_test=False, config=config)
        except Exception:
            print(traceback.format_exc())
            print("Failed trial not marked completed; rerun after resolving the error.")
            raise
        record = {
            "trial": trial_id, "architecture": architecture,
            "training_seed": TRAIN_SEED, "search_seed": SEARCH_SEED,
            **config, "best_epoch": result["best_epoch"],
            "val_acc": result["val_acc"],
            "val_precision": result["val_precision"],
            "val_recall": result["val_recall"],
            "val_f1": result["val_f1"],
            "params": result["params"], "time_min": result["time_min"],
            "model_path": result["model_path"],
        }
        records.append(record)
        tmp = str(csv_path) + ".tmp"
        pd.DataFrame(records).sort_values("trial").to_csv(tmp, index=False)
        os.replace(tmp, csv_path)
        del result
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    df = pd.read_csv(csv_path)
    if len(df) != N_TRIALS or df["trial"].nunique() != N_TRIALS:
        raise RuntimeError(f"Incomplete results for {architecture}")
    best = df.sort_values(["val_f1", "val_acc"], ascending=False).iloc[0]
    config = {key: (int(best[key]) if key in ("CNN_CHANNELS", "D_MODEL", "N_RADIAL_SECTORS")
                    else float(best[key])) for key in ARCH_PARAMS[architecture]}
    summary = {
        "architecture": architecture,
        "architecture_note": ("Classification adaptation of detector backbone; NOT full detection model"
                              if architecture in ("faster_rcnn", "efficientdet") else "Image classifier"),
        "best_trial": int(best["trial"]), "training_seed": TRAIN_SEED,
        "search_seed": SEARCH_SEED, "validation_macro_f1": float(best["val_f1"]),
        "validation_accuracy": float(best["val_acc"]),
        "best_config": config, "best_checkpoint": str(best["model_path"]),
        "n_trials": N_TRIALS,
    }
    atomic_json(best_path, summary)
    df.to_excel(directory / "all_trials.xlsx", index=False)
    print("BEST:", architecture, summary["validation_macro_f1"], config)
    return summary

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=SELECTED_ARCHITECTURES,
                        choices=SELECTED_ARCHITECTURES)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    args, _ = parser.parse_known_args()  # supports execution in notebooks
    global N_TRIALS, BATCH_SIZE
    N_TRIALS = args.trials
    BATCH_SIZE = args.batch_size
    summaries = []
    for architecture in args.models:
        summaries.append(search_architecture(architecture))
        pd.DataFrame([{
            "architecture": x["architecture"],
            "best_trial": x["best_trial"],
            "validation_macro_f1": x["validation_macro_f1"],
            "validation_accuracy": x["validation_accuracy"],
            "best_config": json.dumps(x["best_config"]),
        } for x in summaries]).to_csv(SEARCH_ROOT / "best_models_summary.csv", index=False)
    print("\nStage 1 finished for:", [s["architecture"] for s in summaries])

if __name__ == "__main__":
    main()
