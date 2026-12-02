# Wafer Defect Classification with Geometry-Aware CNN–Mamba

An undergraduate research project investigating accurate deep learning architectures for semiconductor wafer defect classification using the Mixed-type Wafer Defect Dataset (MixedWM38).

The proposed approach combines **Soft Adaptive OPTICS preprocessing** with a **geometry-aware dual-branch CNN and parallel standard–radial Mamba architecture**. The research evaluates preprocessing configurations, model architecture variants, classification performance, computational efficiency and statistical significance.

## Key Results

| Metric                         |            Proposed model |
| ------------------------------ | ------------------------: |
| Test accuracy (%)              | **98.595 ± 0.178** |
| Test Macro-F1 (%)              | **98.544 ± 0.177** |
| Trainable parameters (M)       |          **0.2713** |
| Training time (min)            |         21.2081 ± 2.1604 |
| Mean inference time (ms)       |         31.2525 ± 0.8817 |
| Peak allocated GPU memory (MB) |        388.5336 ± 0.0027 |

These results are from the saved model comparison notebook outputs across **15 training seeds on a fixed dataset partition**. Values are mean ± sample standard deviation where applicable. The proposed model achieved the highest mean accuracy and Macro-F1 and the smallest parameter count among the seven compared architectures. It was not the fastest model in training or inference. Timing and memory figures depend on the experimental environment and measurement protocol.

## Research Approach

### 1. Residual Soft Adaptive OPTICS

The preprocessing study investigates density-based wafer map representations using reachability-distance confidence, core-distance confidence and local density confidence, together with residual defect preservation and spatial context enhancement. Experiment A evaluates weight configurations W1–W6; Experiment B evaluates alternative Soft OPTICS configurations. The selected configurations are W4 and S2, respectively.

The final classification input combines the original wafer map and the selected Soft Adaptive OPTICS representation into a two-channel tensor. This retains the original information while providing an additional density-aware representation.

### 2. Geometry-Aware CNN–Mamba Architecture

The selected architecture is `geometry_parallel_4` (identified as `proposed` in the model comparison). Its components include:

- Separate residual CNN branches for original and Soft Adaptive OPTICS wafer maps, followed by feature fusion.
- Wafer geometry encoding using radial and angular information and a circular mask.
- Two stacked hybrid blocks, each containing a standard Mamba module and a radial Mamba module (four Mamba modules in total).
- Adaptive gated fusion of the standard and radial scan outputs.
- Geometry-masked global pooling and a classification head.

The architecture ablation study compares alternative scan arrangements and geometry-aware variants before the selected architecture is evaluated against external baselines.

## Repository Structure

```text
wafer-defect-classification/
├── data/
│   ├── README.md
│   ├── optics_preprocessing/
│   │   └── README.md
│   └── model_classification/
│       └── README.md
├── experiments/
│   ├── optics_experiment/
│   │   ├── code/
│   │   │   └── notebooks/
│   │   ├── results/
│   │   └── README.md
│   ├── mamba_experiment/
│   │   ├── code/
│   │   ├── results/
│   │   └── README.md
│   └── model_comparison_experiment/
│       ├── code/
│       ├── results/
│       ├── third_party/
│       │   └── README.md
│       └── README.md
├── README.md
├── requirements.txt
└── .gitignore
```

Source code and historical execution notebooks are separated from experimental results. Dataset documentation is maintained centrally under `data/`, while the large dataset archives are stored externally. Consult the individual experiment READMEs for detailed file layouts and execution instructions.

## Experiments

| Experiment                  | Methodology                                                                                                                           | Documentation                                                                   |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------- |
| OPTICS preprocessing        | Experiment A: W1–W6; Experiment B: S2–S7 (S1 is also included in the input dataset); final comparison of seven input configurations | [OPTICS Experiment](experiments/optics_experiment/README.md)                     |
| Mamba architecture ablation | 11 candidate architectures, 20 random-search trials per architecture, followed by evaluation across 15 training seeds                 | [Mamba Experiment](experiments/mamba_experiment/README.md)                       |
| Model comparison            | Seven models, 20 random-search trials per model, 105 model–seed evaluation records, descriptive and statistical analysis             | [Model Comparison Experiment](experiments/model_comparison_experiment/README.md) |

### OPTICS Preprocessing Results

| Experimental stage              | Selected configuration          | Evaluation metric   | Score (%) |
| ------------------------------- | ------------------------------- | ------------------- | --------: |
| Experiment A                    | Original + W4                   | Validation Macro-F1 |   98.3037 |
| Experiment B                    | Original + S2                   | Validation Macro-F1 |   98.3383 |
| Final representation comparison | Original + Soft Adaptive OPTICS | Test Macro-F1       |   98.2835 |

The OPTICS results are from the historical seed-42 notebook outputs, not multi-seed averages. The final dual-channel representation achieved 98.2816% test accuracy. The exported result tables were recovered from saved notebook outputs without rerunning preprocessing or training; their precision is limited to the displayed values.

### Architecture Ablation and Hyperparameter Search

The Mamba experiment uses architecture-specific random search, with best configurations selected by validation Macro-F1 (validation accuracy as the tie-breaker). The selected models are then initialized and trained from scratch using their optimized hyperparameters. The original study uses seed 123 in the Stage 2 ablation results directory. 

### Comparative Model Evaluation

| Model                                        | Mean test accuracy ± SD (%) | Mean test Macro-F1 ± SD (%) |
| -------------------------------------------- | ---------------------------: | ---------------------------: |
| **Proposed (`geometry_parallel_4`)** |    **98.595 ± 0.178** |    **98.544 ± 0.177** |
| ResNet-50                                    |              97.965 ± 0.450 |              97.869 ± 0.444 |
| Faster R-CNN backbone classifier             |              97.909 ± 0.904 |              97.828 ± 0.901 |
| Vision Mamba Tiny (Vim-Tiny)                 |              97.406 ± 0.183 |              97.360 ± 0.179 |
| Swin Transformer Tiny                        |              97.165 ± 0.605 |              97.164 ± 0.585 |
| Vision Transformer Tiny                      |              96.491 ± 0.398 |              96.503 ± 0.373 |
| EfficientNet-B0 backbone classifier          |              94.757 ± 0.503 |              94.670 ± 0.513 |

The Faster R-CNN and `efficientdet` identifiers in the experiment code refer to classification adaptations, not complete object detection systems. The latter uses EfficientNet-B0 rather than full EfficientDet with BiFPN and detection heads.

The saved statistical analysis reports a proposed-model average rank of 1.00 for accuracy, Macro-F1, Macro-precision, Macro-recall and Macro ROC-AUC. The Friedman tests and Holm-adjusted post-hoc comparisons report significant differences against the six baselines within each metric at the 0.05 level. These findings apply to the matched training seeds and fixed dataset partition; they do not independently establish generalization across manufacturing sites or datasets.

## Dataset Access

The study uses the MixedWM38 dataset and its preprocessed derivatives. Two external dataset packages support the experiments:

| Dataset                                            | Usage                                                            | Documentation                                                                    |
| -------------------------------------------------- | ---------------------------------------------------------------- | -------------------------------------------------------------------------------- |
| Wafer Defect Classification - OPTICS Dataset       | Experiment A, Experiment B and OPTICS representation comparison  | [OPTICS dataset documentation](data/optics_preprocessing/README.md)               |
| Wafer Defect Classification - Preprocessed Dataset | Shared two-channel input for Mamba ablation and model comparison | [Model classification dataset documentation](data/model_classification/README.md) |

See [Dataset Documentation](data/README.md) for access instructions, internal filenames, dataset versions, attribution and licensing conditions. The original data source is [Mixed-type Wafer Defect Datasets on Kaggle](https://www.kaggle.com/datasets/co1d7era/mixedtype-wafer-defect-datasets); see also the [original WaferMap repository](https://github.com/Junliangwangdhu/WaferMap).

Use the provided labels and fixed `split_indices.npz` files rather than generating a new partition when reproducing the reported experiments. Dataset access may require permission. Verify the exact archived version and extraction paths before running the notebooks.

## Environment and Installation

The experiments were developed in Kaggle and Google Colab. The recorded seven-model random-search environment includes:

| Component    | Recorded version |
| ------------ | ---------------- |
| Python       | 3.11.14          |
| PyTorch      | 2.4.1+cu121      |
| Torchvision  | 0.19.1+cu121     |
| Mamba SSM    | 2.2.5            |
| timm         | 1.0.15           |
| Transformers | 4.50.0           |
| Tokenizers   | 0.21.1           |

A Linux CUDA-enabled environment is recommended for Mamba training. Python 3.11 is recommended for the recorded model-comparison setup. Analysis of saved CSV files does not require a GPU. The [requirements.txt](requirements.txt) file lists common dependencies and recorded core versions; it is not a full environment lock for every notebook.

### Set up a training environment (Linux / CUDA 12.1 reference)

From the repository root, create a separate environment and install the matching CUDA-enabled PyTorch packages first:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel packaging ninja
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-build-isolation -r requirements.txt
```

Mamba SSM may require a compatible prebuilt wheel or a CUDA compiler/toolkit, depending on the machine. The PyTorch wheel alone does not provide every tool required to compile CUDA extensions. Check the [Mamba installation documentation](https://github.com/state-spaces/mamba) and use the environment recorded in the historical notebooks where possible. Verify the setup before training:

```bash
python -c "import torch, mamba_ssm; print(torch.__version__, torch.cuda.is_available(), mamba_ssm.__version__)"
```

Vision Mamba uses an external implementation and may require its own compatible environment or custom CUDA extensions. Follow [Third-Party Model Implementations](experiments/model_comparison_experiment/third_party/README.md) and the upstream installation instructions. Do not substitute the unrelated MambaVision implementation for the Vim baseline. The optional historical environment-check dependencies are noted in `requirements.txt`.

For analysis only, a separate CPU environment with `numpy`, `pandas`, `scipy`, `statsmodels`, `matplotlib`, `scikit-learn`, `openpyxl` and `jupyterlab` is sufficient for the core CSV-based analysis; Colab-specific upload/download cells may need adjustment.

## Reproducing the Experiments

1. Obtain the required datasets using the documentation under `data/`.
2. For OPTICS, use the archived consolidated datasets to run the evaluation notebooks without regenerating every intermediate wafer map. Regeneration is optional and computationally expensive. Existing saved outputs and CSV files can be inspected without retraining.
3. Run the Mamba Stage 1 random search and Stage 2 architecture ablation, or inspect the historical configurations and results already retained.
4. Run the model comparison Stage 1 and Stage 2 scripts using the selected architecture and each model's own optimized hyperparameters. Use the original 15 training seeds for comparison.
5. Use the evaluation metrics and Friedman/Holm analysis notebooks with the complete 105 model–seed numerical records. Avoid counting duplicate copies of result files.

The original scripts and notebooks contain Kaggle/Colab-specific paths. Update dataset roots, configuration directories, external Vim source paths, notebook input paths and output locations to match your environment. Historical notebooks may retain original paths intentionally as execution records. Exact numerical reproduction depends on the archived dataset, source revisions, GPU hardware and package versions; some CUDA operations may be nondeterministic.

## Research Artifacts

The repository preserves available source code, historical notebook outputs, random-search trial plans, selected hyperparameters, evaluation tables and statistical results. Large model weights, dataset archives and environment snapshots may be kept externally. Refer to the individual experiment READMEs for retained artifacts and limitations. The full multi-seed ablation records and any externally stored artifacts should be preserved privately for audit and reproducibility.

## Attribution and Licensing

The original dataset was introduced by J. Wang, C. Xu, Z. Yang, J. Zhang and X. Li, "Deformable Convolutional Networks for Efficient Mixed-type Wafer Defect Pattern Recognition," *IEEE Transactions on Semiconductor Manufacturing*, 2020. DOI: [10.1109/TSM.2020.3020985](https://doi.org/10.1109/TSM.2020.3020985).

Credit is also given to Dr. Uzma Batool for the C7 and C9 label corrections acknowledged in the original dataset documentation.

The Vision Mamba baseline is obtained from the [official Vision Mamba repository](https://github.com/hustvl/Vim). See the [third-party documentation](experiments/model_comparison_experiment/third_party/README.md) for citation, license and usage details.

Rights to the original dataset and third-party implementations remain with their respective copyright holders. The original Kaggle dataset states "Data files © Original Authors." Preprocessing does not grant new rights to redistribute the underlying data. Users must comply with applicable permissions and licenses. No blanket open-source license for this research repository is asserted by this README.
