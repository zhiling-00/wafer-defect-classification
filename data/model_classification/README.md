# Preprocessed Wafer Defect Classification Dataset

## Overview

This directory documents the shared preprocessed wafer map dataset used in this undergraduate research project on wafer defect classification. It provides two complementary input representations: the original wafer map and the Soft Adaptive OPTICS map.

The same dataset supports the following experiments:

| Experiment | Purpose |
| --- | --- |
| [Mamba Experiment](../experiments/mamba_experiment/) | Hyperparameter optimization and architecture ablation across 11 candidate architectures, including the selected `geometry_parallel_4` architecture. |
| [Model Comparison Experiment](../experiments/model_comparison_experiment/) | Hyperparameter optimization and comparative evaluation of the proposed architecture and six baseline models. |

Both experiments reference a single shared dataset rather than maintaining separate copies. Large NumPy arrays and dataset archives are hosted separately rather than committed to GitHub.

## Dataset Access

- **Hosting platform:** Kaggle
- **Dataset page:** [Wafer Defect Classification – Preprocessed Dataset](https://www.kaggle.com/datasets/kohzhiling/wafer-defect-classification-preprocessed-dataset/data)
- **Archive:** `model_ablation_dataset.zip`
- **Dataset version:** The exact Kaggle version used for the reported experiments has not yet been documented; verify and record it before reproduction.

Download the dataset from its Kaggle page and extract it under this directory. If the dataset is private, access permission from the dataset owner is required.

## Directory Structure

```text
data/
├── README.md
└── model_ablation_dataset/
    ├── original/
    │   └── original_wafer_maps.npy
    ├── soft_optics/
    │   └── soft_optics_maps_s2.npy
    ├── labels.npy
    ├── split_indices.npz
    └── metadata.json
```

The expected structure follows the input requirements of the Mamba architecture random-search and ablation scripts and the seven-model random-search script. Check that the downloaded files have this structure before running either experiment. The extracted dataset is stored locally in this directory but is not committed to GitHub.

## File Description

| File                                    | Description                                                                     |
| --------------------------------------- | ------------------------------------------------------------------------------- |
| `original/original_wafer_maps.npy`    | Original wafer map input representation.                                        |
| `soft_optics/soft_optics_maps_s2.npy` | Soft Adaptive OPTICS input representation.                                      |
| `labels.npy`                          | Ground-truth integer class labels.                                              |
| `split_indices.npz`                   | Fixed dataset partition indices (`train_idx`, `val_idx`, and `test_idx`). |
| `metadata.json`                       | Dataset metadata, including `num_classes`.                                    |

## Input Representation

The Mamba architecture experiment and seven-model random-search scripts combine the original and Soft Adaptive OPTICS maps as a two-channel input tensor of shape `(2, H, W)`, where `H` and `W` are the wafer map height and width. The first channel represents the original wafer map, and the second channel represents the Soft Adaptive OPTICS map. Both representations are loaded as `float32`, and the corresponding class labels are loaded as `int64`.

## Using the Dataset

### Kaggle Notebooks

1. Open the experiment notebook on Kaggle.
2. Use **Add Input** (or the equivalent dataset input control) to attach the dataset.
3. Check the mounted folder using the following command:

   ```python
   from pathlib import Path

   for p in Path('/kaggle/input').rglob('original_wafer_maps.npy'):
       print(p.parent.parent)
   ```
4. Set `PREPROCESSED_DIR` in the experiment script to the printed directory corresponding to this dataset. The original scripts use the following historical Kaggle mount path:

   ```python
   from pathlib import Path

   PREPROCESSED_DIR = Path(
       '/kaggle/input/datasets/kohzhiling/mamba-ablation-dataset/model_ablation_dataset'
   )
   ```

   The currently documented Kaggle dataset has a different identifier from the historical path above. Use the actual directory printed in step 3 for both experiments; do not assume the old path still exists. Verify that all five required files are present and that the dataset version matches the one used for the reported results.

### Local Environment

After downloading and extracting the dataset into the repository's `data/` directory, update `PREPROCESSED_DIR` to point to `data/model_ablation_dataset` relative to the repository root, or use its absolute path. The remaining input filenames should stay unchanged. The experiment scripts were originally written for Kaggle; other Kaggle-specific paths and dependencies also need to be configured for local execution.

## Reproducibility

Use the supplied `split_indices.npz` rather than generating new training, validation, and testing partitions. The same input representations, labels, and partition indices should be used across the Mamba and Model Comparison experiments to maintain a consistent data-level evaluation protocol. Training seeds are varied independently of the fixed dataset partitions. Record the exact dataset version used for each experiment and verify that the shared copy matches the original experimental inputs. Experiment-specific seed lists, retained outputs, hyperparameters, and evaluation results should be documented in the corresponding experiment README rather than in this shared dataset README.

## Original Data Source and License

- **Original dataset name:** Mixed-type Wafer Defect Dataset (MixedWM38)
- **Original authors:** J. Wang, C. Xu, Z. Yang, J. Zhang, and X. Li
- **Original source (Kaggle):** [Mixed-type Wafer Defect Datasets](https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets)
- **Original source (GitHub):** [WaferMap](https://github.com/Junliangwangdhu/WaferMap)
- **Original license:** Data files © Original Authors, as stated on the Kaggle dataset page.
- **DOI:** [10.1109/TSM.2020.3020985](https://doi.org/10.1109/TSM.2020.3020985)

### Citation

J. Wang, C. Xu, Z. Yang, J. Zhang, and X. Li, "Deformable Convolutional Networks for Efficient Mixed-type Wafer Defect Pattern Recognition," *IEEE Transactions on Semiconductor Manufacturing*, 2020, doi: 10.1109/TSM.2020.3020985.

### Acknowledgement

Credit is given to the original authors for providing the wafer map dataset and to Dr. Uzma Batool from Universiti Teknologi Malaysia for correcting the C7 and C9 label errors.

The dataset used in this research is a preprocessed derivative of the original MixedWM38 dataset. The preprocessing contributions include Soft Adaptive OPTICS representations and the preparation of fixed training, validation, and testing partitions.

All rights to the original dataset remain with its respective copyright holders. The preprocessing and accompanying research code do not override the original data owner's rights or licensing conditions. Users must comply with the applicable usage and redistribution requirements. The copyright notice is not an explicit redistribution license; confirm permission before publicly sharing the derivative dataset.
