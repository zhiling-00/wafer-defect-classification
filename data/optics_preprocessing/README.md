# OPTICS Preprocessing Datasets

## Overview

This directory documents the preprocessed wafer map datasets used in the OPTICS experiments of an undergraduate research project on semiconductor wafer defect classification. The datasets are derived from the Mixed-type Wafer Defect Dataset (MixedWM38) and support the evaluation of Fixed OPTICS, Adaptive OPTICS and the proposed Residual Soft Adaptive OPTICS preprocessing method.

The three consolidated datasets support a sequential experimental workflow: weight configuration tuning (Experiment A), Soft Adaptive OPTICS parameter tuning (Experiment B), and comparison of the selected preprocessing representation with alternative representations. The selected Soft Adaptive OPTICS map (S2) is subsequently used with the original wafer map in the Mamba architecture and model comparison experiments. The smaller dataset for those downstream experiments is documented separately in [Model Classification Datasets](../model_classification/README.md).

## Dataset Access

- **Hosting platform:** Kaggle
- **Dataset title:** Wafer Defect Classification - OPTICS Dataset
- **Dataset page:**[Wafer Defect Classification - OPTICS Dataset](https://www.kaggle.com/datasets/kohzhiling/wafer-defect-classification-optics-dataset/data)

The large NumPy arrays are stored externally instead of being committed to GitHub. Dataset access may require permission from the dataset owner.

| Archive                           | Approximate upload size | Purpose                           |
| --------------------------------- | ----------------------: | --------------------------------- |
| `wafer_experiment_A.zip`        |                 1.41 GB | Weight configurations W1–W6      |
| `wafer_experiment_B.zip`        |                 1.46 GB | Soft OPTICS configurations S1–S7 |
| `optics_comparison_dataset.zip` |               279.11 MB | Final representation comparison   |

## Dataset Structure

The following is the expected extracted layout, based on the archived dataset folder listings and notebook input paths. If Kaggle extracts the files differently, locate the directories containing the corresponding arrays and adjust the notebook paths accordingly.

### Experiment A — Weight Configuration Tuning

```text
wafer_experiment_A/
├── original_wafer_maps.npy
├── soft_optics_maps_w1.npy
├── soft_optics_maps_w2.npy
├── soft_optics_maps_w3.npy
├── soft_optics_maps_w4.npy
├── soft_optics_maps_w5.npy
├── soft_optics_maps_w6.npy
├── labels.npy
├── metadata.json
└── split_indices.npz
```

The dataset provides the original wafer maps and six candidate Soft Adaptive OPTICS weight configurations. Experiment A compares an original-map baseline, six single-channel Soft OPTICS inputs and six dual-channel inputs, for 13 classification configurations. Selection is based on validation Macro-F1. W4 is the selected weight configuration in the recorded experiment.

### Experiment B — Soft OPTICS Parameter Tuning

```text
wafer_experiment_B/
├── original_wafer_maps.npy
├── soft_optics_maps_s1.npy
├── soft_optics_maps_s2.npy
├── soft_optics_maps_s3.npy
├── soft_optics_maps_s4.npy
├── soft_optics_maps_s5.npy
├── soft_optics_maps_s6.npy
├── soft_optics_maps_s7.npy
├── labels.npy
├── metadata.json
└── split_indices.npz
```

Experiment B investigates alternative Soft Adaptive OPTICS parameter configurations following weight selection in Experiment A. The archived classification notebook loads S1–S7 but evaluates S2–S7 in single- and dual-channel modes (12 classification configurations). S1 is retained because it is required by the notebook's loading and input checks. S2 is selected based on validation Macro-F1.

### Final OPTICS Representation Comparison

```text
optics_comparison_dataset/
├── original/
│   └── original_wafer_maps.npy
├── fixed_optics/
│   └── fixed_optics_maps.npy
├── adaptive_optics/
│   └── adaptive_optics_maps.npy
├── soft_optics/
│   └── soft_optics_maps_s2.npy
├── labels.npy
├── metadata.json
├── split_indices.npz
└── unique_label_patterns.npy
```

This dataset combines the original, Fixed OPTICS, Adaptive OPTICS and selected Residual Soft Adaptive OPTICS maps. The final comparison evaluates seven input configurations: the original map, each of the three OPTICS representations individually, and the original map paired with each of the three OPTICS representations. The dual-channel original + Soft Adaptive OPTICS representation was selected for the downstream classification experiments.

## File Descriptions

| File                          | Description                                                                                 |
| ----------------------------- | ------------------------------------------------------------------------------------------- |
| `original_wafer_maps.npy`   | Original wafer map input representation.                                                    |
| `soft_optics_maps_w*.npy`   | Soft Adaptive OPTICS maps for the candidate weight configurations.                          |
| `soft_optics_maps_s*.npy`   | Soft Adaptive OPTICS maps for the candidate parameter configurations.                       |
| `fixed_optics_maps.npy`     | Fixed OPTICS representation.                                                                |
| `adaptive_optics_maps.npy`  | Adaptive OPTICS representation.                                                             |
| `labels.npy`                | Ground-truth integer class labels aligned with the wafer maps.                              |
| `split_indices.npz`         | Stored training, validation and testing indices (`train_idx`, `val_idx`, `test_idx`). |
| `metadata.json`             | Dataset metadata, including the number of classes.                                          |
| `unique_label_patterns.npy` | Unique label patterns saved by the preprocessing pipeline.                                  |

Single-channel experiments use an individual wafer map representation. Dual-channel experiments combine the original map and a corresponding OPTICS map into an input tensor of shape `(2, H, W)`, where `H` and `W` are the map height and width.

## Experimental Usage

The associated notebooks are available in the [OPTICS Experiment](../../experiments/optics_experiment/README.md).

| Notebook                                   | Required input                                                                     |
| ------------------------------------------ | ---------------------------------------------------------------------------------- |
| `optics_preprocessing.ipynb`             | Original `Wafer_Map_Datasets.npz` (required only to regenerate representations). |
| `experiment_a_weight_tuning.ipynb`       | `wafer_experiment_A/`                                                            |
| `experiment_b_parameter_tuning.ipynb`    | `wafer_experiment_B/`                                                            |
| `optics_representation_comparison.ipynb` | `optics_comparison_dataset/`                                                     |

## Using the Dataset

### Kaggle

1. Attach the dataset to a notebook through **Add Input** (or the equivalent data input control).
2. Check the actual mounted locations. For example:

   ```python
   from pathlib import Path

   for p in Path('/kaggle/input').rglob('original_wafer_maps.npy'):
       print(p)
   ```
3. If the dataset is mounted as ZIP archives rather than extracted directories, extract the required archive into a writable working directory, with sufficient disk space for the uncompressed arrays. Kaggle input directories are read-only.
4. Set `PREPROCESSED_DIR` in the relevant classification notebook to the actual extracted dataset root. For Experiment A and B, this is the folder containing `original_wafer_maps.npy`. For the comparison dataset, this is the folder containing `original/`, `fixed_optics/`, `adaptive_optics/` and `soft_optics/`.
5. Skip or adapt the original Colab-specific unzip cells if the datasets are already extracted.

The original notebooks reference `/content/wafer_experiment_A`, `/content/wafer_experiment_B`, and `/content/wafer_preprocessed_merged_latest`. The final comparison dataset is now documented as `optics_comparison_dataset/`; update its path to reflect the actual folder name.

### Local environment or Google Colab

Download and extract only the archive required by the experiment. Set `PREPROCESSED_DIR` to the corresponding directory and preserve the internal NumPy filenames. Configure the Python environment and dependencies required by the notebooks before running them.

## Reproducibility

Use the supplied split indices, labels and corresponding wafer map arrays without independently shuffling their sample order. Before comparing representations, verify that all arrays have matching sample counts and that the labels and split indices correspond to the same sample ordering. Verify that the partitions match across packages if a cross-package comparison assumes identical splits.

Experiments A and B use validation results for configuration selection; the final representation comparison reports test results. The recorded configuration identifiers are W4 and S2. Refer to the archived metadata and original experiment records for the exact historical parameter values; the configuration identifiers alone do not establish those numerical settings.

The historical notebooks and numerical result tables are retained separately in the experiment directory. They are not part of the dataset archives.

## Original Data Source and License

- **Original dataset name:** Mixed-type Wafer Defect Dataset (MixedWM38)
- **Original authors:** J. Wang, C. Xu, Z. Yang, J. Zhang, and X. Li
- **Original source (Kaggle):** [Mixed-type Wafer Defect Datasets](https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets)
- **Original source (GitHub):** [WaferMap](https://github.com/Junliangwangdhu/WaferMap)
- **Original rights statement:** Data files © Original Authors, as stated on the original Kaggle dataset page.
- **DOI:** [10.1109/TSM.2020.3020985](https://doi.org/10.1109/TSM.2020.3020985)

### Citation

J. Wang, C. Xu, Z. Yang, J. Zhang, and X. Li, "Deformable Convolutional Networks for Efficient Mixed-type Wafer Defect Pattern Recognition," *IEEE Transactions on Semiconductor Manufacturing*, 2020, doi: 10.1109/TSM.2020.3020985.

### Acknowledgement

Credit is given to the original authors for providing the wafer map dataset and to Dr. Uzma Batool from Universiti Teknologi Malaysia for correcting the C7 and C9 label errors, as acknowledged in the original Kaggle dataset description.

This research contributes OPTICS-based preprocessing, candidate feature representations, dataset preparation and experimental evaluation. It does not claim ownership of the original wafer maps or labels. The preprocessing and accompanying research code do not override the original copyright holders' rights or licensing conditions. An explicit redistribution license has not been confirmed; obtain the necessary permission before making the derived dataset publicly available.
