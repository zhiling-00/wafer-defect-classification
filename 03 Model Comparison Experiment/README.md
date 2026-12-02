# Model Comparison Experiment

This experiment evaluates the classification performance and computational efficiency of the proposed geometry-aware CNN–Mamba architecture against six baseline architectures for semiconductor wafer defect classification on the MixedWM38 dataset.

The proposed architecture, `geometry_parallel_4`, was selected in the [Mamba Architecture Experiment](../mamba_experiment/README.md) and is identified as `proposed` in this experiment. The comparison consists of architecture-specific hyperparameter optimization, multi-seed model evaluation, descriptive performance analysis, and statistical significance testing.

## Repository Structure

```text
model_comparison_experiment/
├── code/
│   ├── stage1_random_search.py
│   ├── stage2_model_comparison.py
│   └── notebooks/
│       ├── stage1_random_search/
│       │   ├── random_search_efficientdet.ipynb
│       │   ├── random_search_faster_rcnn.ipynb
│       │   ├── random_search_proposed.ipynb
│       │   ├── random_search_resnet.ipynb
│       │   ├── random_search_swin.ipynb
│       │   ├── random_search_vim_tiny.ipynb
│       │   └── random_search_vit.ipynb
│       ├── evaluation_metrics_analysis.ipynb
│       └── friedman_holm_statistical_analysis.ipynb
├── results/
│   ├── stage1_hyperparameter_search/
│   │   ├── efficientdet/
│   │   ├── faster_rcnn/
│   │   ├── proposed/
│   │   ├── resnet/
│   │   ├── swin/
│   │   ├── vim_tiny/
│   │   └── vit/
│   ├── stage2_model_comparison/
│   │   └── seed_<id>/
│   ├── summary/
│   │   ├── all_seeds_results.csv
│   │   └── per_seed/
│   └── statistical_analysis/
│       ├── accuracy/
│       ├── macro_f1/
│       ├── macro_precision/
│       ├── macro_recall/
│       ├── macro_auc/
│       └── summary/
├── third_party/
│   └── README.md
└── README.md
```

The Python scripts are the main experimental implementations. The seven Stage 1 notebooks preserve the original Kaggle execution code and historical training outputs for their respective architectures. The seed directory shown above is a naming pattern for retained detailed outputs, rather than a literal folder name; the full numerical comparison covers all 15 seeds.

## Dataset

This experiment uses the same shared preprocessed MixedWM38 dataset as the Mamba architecture ablation study. The recorded random-search execution reports 38,015 wafer maps, a spatial resolution of 52 × 52, and 38 defect classes.

Each sample consists of two complementary input channels:

- Channel 0: original wafer map.
- Channel 1: Soft Adaptive OPTICS map.

The original input tensor has shape `(2, 52, 52)`. The ViT, Swin and Vim-Tiny implementations resize the input to 224 × 224 where required by their architectures. The Faster R-CNN backbone adapter constructs a third channel from the mean of the two input channels. Fixed training, validation and testing indices are supplied with the dataset and shared across the compared models.

For dataset access, input file descriptions, attribution and licensing, refer to the [Dataset Documentation](../../data/README.md).

## Compared Architectures

| Identifier       | Model                                                                         | Implementation                                                                         |
| ---------------- | ----------------------------------------------------------------------------- | -------------------------------------------------------------------------------------- |
| `proposed`     | **Geometry-aware dual-branch CNN with parallel standard–radial Mamba** | Selected `geometry_parallel_4` architecture                                          |
| `resnet`       | ResNet-50                                                                     | `resnet50` via timm                                                                  |
| `vit`          | Vision Transformer Tiny (ViT-Tiny)                                            | `vit_tiny_patch16_224` via timm                                                      |
| `swin`         | Swin Transformer Tiny (Swin-Tiny)                                             | `swin_tiny_patch4_window7_224` via timm                                              |
| `vim_tiny`     | Vision Mamba Tiny (Vim-Tiny)                                                  | Official Vision Mamba implementation adapted for classification                        |
| `faster_rcnn`  | Faster R-CNN backbone classifier                                              | ResNet-50-FPN backbone with a classification head                                      |
| `efficientdet` | EfficientNet-B0 backbone classifier                                           | EfficientDet-associated backbone family, implemented with `efficientnet_b0` via timm |

The Faster R-CNN and EfficientDet identifiers are retained for consistency with the original code and result files. These baselines are **classification adaptations, not full object detection models**. The Faster R-CNN adapter does not train the region proposal network or ROI heads, and the EfficientNet-B0 adapter does not implement EfficientDet's BiFPN or detection heads. The dataset and evaluation task concern image-level classification rather than bounding-box detection.

The proposed model contains separate residual CNN branches for the original and OPTICS representations, wafer geometry encoding, two stacked standard–radial Mamba hybrid blocks (four Mamba modules in total), adaptive gated fusion, geometry-masked pooling, and a classification head.

## Experimental Methodology

### Stage 1: Hyperparameter Optimization

The random-search script evaluates 20 distinct hyperparameter configurations per model using an architecture-specific search space. Models are trained from scratch, and the best configuration is selected using validation Macro-F1, with validation accuracy as the tie-breaker. Test-set evaluation is disabled during this search.

| Setting                 | Value in the Stage 1 script  |
| ----------------------- | ---------------------------- |
| Number of models        | 7                            |
| Trials per model        | 20                           |
| Planned total trials    | 140                          |
| Random-search seed      | 100                          |
| Training seed           | 42                           |
| Maximum epochs          | 20                           |
| Batch size              | 32                           |
| Early stopping patience | 4 epochs                     |
| Optimizer               | AdamW                        |
| Learning rate scheduler | Cosine annealing             |
| Loss function           | Class-weighted cross-entropy |
| Selection criterion     | Validation Macro-F1          |

#### Hyperparameter Search Space

| Hyperparameter            | Candidate values             | Applicable architectures |
| ------------------------- | ---------------------------- | ------------------------ |
| Learning rate             | `1e-4`, `2e-4`, `5e-4` | All models               |
| Weight decay              | `1e-5`, `1e-4`, `1e-3` | All models               |
| Dropout                   | `0.1`, `0.2`, `0.3`    | All models               |
| CNN channels              | `32`, `48`, `64`       | Proposed model           |
| Mamba embedding dimension | `64`, `96`, `128`      | Proposed model           |
| Radial sectors            | `4`, `8`, `12`, `16` | Proposed model           |

Each architecture's selected configuration is stored in `best_configuration.json` for use during Stage 2.

### Stage 2: Multi-Seed Model Comparison

The seven selected architectures are evaluated using their optimized hyperparameters across the following 15 training seeds:

```text
5, 12, 14, 15, 30, 35, 40, 42, 45, 47, 50, 52, 67, 99, 100
```

The evaluation notebook's saved output confirms a complete set of 105 model–seed records (7 models × 15 seeds), with each architecture represented under every seed. These are repeated training runs on a fixed data partition, not 15 independent train/test splits.

### Evaluation Metrics

The [evaluation metrics notebook](code/notebooks/evaluation_metrics_analysis.ipynb) calculates the mean and sample standard deviation (SD, `ddof=1`) across the 15 common seeds for each model. It checks for missing values, duplicate model–seed records, and incomplete seed coverage before calculating summaries.

| Category                   | Metric                                      |
| -------------------------- | ------------------------------------------- |
| Classification performance | Test accuracy                               |
| Classification performance | Macro-precision                             |
| Classification performance | Macro-recall                                |
| Classification performance | Macro-F1                                    |
| Classification performance | Macro ROC-AUC                               |
| Computational efficiency   | Training time (minutes)                     |
| Computational efficiency   | Mean inference time (milliseconds)          |
| Computational efficiency   | Peak allocated GPU memory (MB, as recorded) |
| Model complexity           | Parameter count (millions)                  |

Inference time and GPU memory comparisons should be interpreted in the context of the recorded hardware, software environment and measurement protocol.

### Statistical Significance Analysis

The [Friedman and Holm statistical analysis notebook](code/notebooks/friedman_holm_statistical_analysis.ipynb) compares the seven architectures across matched training seeds for five metrics:

- Accuracy
- Macro-F1
- Macro-precision
- Macro-recall
- Macro ROC-AUC

The Friedman test is used to assess differences among the architectures. Models are ranked separately within each seed, with higher performance assigned a better rank and ties assigned average ranks. The proposed model is used as the control for post-hoc comparisons against the six baselines. Two-sided normal-approximation p-values are calculated from average-rank differences and adjusted using the Holm procedure within each metric, at a significance level of 0.05.

The adjustment is performed separately for each metric, rather than jointly across all five metrics. Statistical significance is interpreted alongside the observed performance differences, resource costs and the fixed-partition evaluation design.

## Experimental Results

The following results are taken from the saved execution outputs of the evaluation metrics and statistical analysis notebooks. Values summarize all 15 training seeds, rather than a single selected seed.

### Classification Performance

| Model                    |              Accuracy (%) |              Macro-F1 (%) |
| ------------------------ | ------------------------: | ------------------------: |
| **Proposed**       | **98.595 ± 0.178** | **98.544 ± 0.177** |
| ResNet-50                |           97.965 ± 0.450 |           97.869 ± 0.444 |
| Faster R-CNN backbone    |           97.909 ± 0.904 |           97.828 ± 0.901 |
| Vim-Tiny                 |           97.406 ± 0.183 |           97.360 ± 0.179 |
| Swin-Tiny                |           97.165 ± 0.605 |           97.164 ± 0.585 |
| ViT-Tiny                 |           96.491 ± 0.398 |           96.503 ± 0.373 |
| EfficientNet-B0 backbone |           94.757 ± 0.503 |           94.670 ± 0.513 |

Values are mean ± sample SD, converted from proportions to percentages and rounded to three decimal places. The proposed model achieves the highest mean accuracy and Macro-F1 among the evaluated models.

### Proposed Model: Computational Efficiency

| Metric                         |  Mean ± sample SD |
| ------------------------------ | -----------------: |
| Training time (min)            |  21.2081 ± 2.1604 |
| Mean inference time (ms)       |  31.2525 ± 0.8817 |
| Peak allocated GPU memory (MB) | 388.5336 ± 0.0027 |
| Parameters (M)                 |   0.2713 ± 0.0000 |

The proposed model has the lowest recorded parameter count and the second-lowest mean peak allocated GPU memory among the seven models in the saved evaluation summary. The EfficientNet-B0 backbone uses less GPU memory (241.5483 MB on average). The proposed model is not the fastest model in either training or inference; the results demonstrate a trade-off between classification performance, compactness and execution time.

### Statistical Results

| Metric          | Friedman chi-square |   p-value | Proposed average rank |
| --------------- | ------------------: | --------: | --------------------: |
| Accuracy        |           77.971429 | 9.371e-15 |                  1.00 |
| Macro-F1        |           77.971429 | 9.371e-15 |                  1.00 |
| Macro-precision |           78.057143 | 8.997e-15 |                  1.00 |
| Macro-recall    |           77.971429 | 9.371e-15 |                  1.00 |
| Macro ROC-AUC   |           77.714286 | 1.059e-14 |                  1.00 |

All five Friedman tests are significant at the 0.05 level. The saved Holm-adjusted post-hoc outputs report significant proposed-versus-baseline differences for all six baselines within each evaluated metric. These results apply to the recorded experimental protocol and common dataset partition.

## Experimental Output Files

### Stage 1 Outputs

The results are organized by model identifier under `results/stage1_hyperparameter_search/`.

| File                        | Description                                                                        |
| --------------------------- | ---------------------------------------------------------------------------------- |
| `search_results.csv`      | Trial-level hyperparameters and validation metrics                                 |
| `search_results.xlsx`     | Spreadsheet copy of trial results, originally generated as `all_trials.xlsx`     |
| `best_configuration.json` | Selected hyperparameter configuration and validation performance                   |
| `trial_plan.json`         | Randomly sampled configurations and seed information                               |
| `best_models_summary.csv` | Best-configuration summary from the corresponding search execution, where retained |

The seven historical notebooks are kept in `code/notebooks/stage1_random_search/` instead of the results directories.

### Stage 2 Outputs and Summary

Detailed outputs are organized by seed and architecture under `results/stage2_model_comparison/`. Seed folders use three-digit identifiers (e.g., `seed_005`). Their original per-seed CSV filenames use the numeric seed (e.g., `results_seed_5.csv`).

The full numerical comparison is represented by `all_seeds_results.csv` and the individual `results_seed_*.csv` files. In the lightweight repository layout, the per-seed CSV files can be retained under `results/summary/per_seed/` regardless of which detailed model folders are published. Keep the complete numerical evidence across all 15 seeds for reproducibility, and avoid counting the same seed CSV twice when combining results.

The metrics notebook creates numerical and formatted summary DataFrames. If exported, suggested filenames are `evaluation_metrics_mean_std.csv` and `evaluation_metrics_formatted.csv` under `results/summary/`.

### Statistical Analysis Outputs

The statistical notebook generates three CSV files for each metric: Friedman test results, model rankings and Holm-adjusted post-hoc comparisons. The organized output layout groups those files into `accuracy/`, `macro_f1/`, `macro_precision/`, `macro_recall/` and `macro_auc/`.

For example, the Macro-F1 directory contains:

```text
macro_f1/
├── macro_f1_friedman.csv
├── macro_f1_rankings.csv
└── macro_f1_holm_posthoc.csv
```

The three combined files are organized under `results/statistical_analysis/summary/`:

| File                             | Contents                                                   |
| -------------------------------- | ---------------------------------------------------------- |
| `all_metrics_friedman.csv`     | Friedman statistics and p-values for all five metrics      |
| `all_metrics_rankings.csv`     | Per-model means, sample SDs and average ranks              |
| `all_metrics_holm_posthoc.csv` | Proposed-versus-baseline comparisons and adjusted p-values |

## Reproducing the Experiments

### Environment and Dependencies

Training was performed using Kaggle notebooks with CUDA-enabled PyTorch. The supplied EfficientNet-B0 search notebook records the following software versions:

| Dependency   | Recorded version |
| ------------ | ---------------- |
| Python       | 3.11.14          |
| PyTorch      | 2.4.1+cu121      |
| Torchvision  | 0.19.1+cu121     |
| Mamba SSM    | 2.2.5            |
| timm         | 1.0.15           |
| Transformers | 4.50.0           |
| Tokenizers   | 0.21.1           |

These versions describe the inspected historical notebook, not a verified environment lock for every model run. Other required packages include NumPy, pandas, scikit-learn, Matplotlib, openpyxl, SciPy and statsmodels. A compatible CUDA environment and Mamba installation are needed for the Mamba-based models. See the [third-party implementation documentation](third_party/README.md) for Vision Mamba installation and attribution.

### 1. Prepare the Dataset

Follow the [Dataset Documentation](../../data/README.md) to obtain the preprocessed data. Attach it to the Kaggle notebook or extract it locally, and set `PREPROCESSED_DIR` in the training scripts to the actual dataset directory. Preserve the original split indices and class labels.

### 2. Run Stage 1 Random Search

From the `model_comparison_experiment/` directory, after configuring the dataset path, output directory and dependencies, a single-model search can be launched using the Stage 1 command-line interface:

```bash
python code/stage1_random_search.py --models proposed --trials 20 --batch-size 32
```

Replace `proposed` with any of the model identifiers to run its search. Multiple architectures can also be supplied to `--models`. The uploaded source version contains a full-width comma in `SELECTED_ARCHITECTURES` between `vim_tiny` and `swin`; if it remains in the repository copy, replace it with an ordinary ASCII comma before execution.

The original notebooks reference Kaggle-specific script and environment archive paths. They are retained as historical execution records and may require path changes to run again.

### 3. Run Stage 2 Model Comparison

Configure `stage2_model_comparison.py` to use the shared dataset, the selected Stage 1 best configurations and an appropriate output directory. Use the 15 seeds listed above. Consult the script's actual settings for its invocation and seed selection; the exact Stage 2 command-line interface was not verified in preparing this documentation.

### 4. Reproduce the Evaluation Metrics

Open `code/notebooks/evaluation_metrics_analysis.ipynb` and make `all_seeds_results.csv` available to the notebook. The original notebook looks for this file in the Colab `/content/` directory or the current working directory. Update its input path for the reorganized repository if required. The executable seed list and saved output include seed `100`, not `123` as stated in the historical introductory Markdown cell.

### 5. Reproduce the Statistical Analysis

Open `code/notebooks/friedman_holm_statistical_analysis.ipynb`. The original notebook expects an archive named `final results.zip` containing the individual seed CSVs. Either recreate that archive from the 15 original CSVs or update its input-loading cell to read `results/summary/per_seed/` directly. Use only one copy of each seed's results. The notebook generates statistical CSVs in a single output directory; they may subsequently be grouped into the metric-specific folders shown above.

### Reproducibility Notes

- Preserve all 15 seeds' numerical results, regardless of which checkpoints or detailed model outputs are published.
- Retain the original random-search trial plans and best configuration files. Verify any separately archived Stage 1 configuration files before removing duplicates.
- Update hardcoded Kaggle and Colab paths to match the working environment. Existing historical records may still contain their original paths.
- Record the exact dataset version, Vision Mamba source revision and hardware details when available. CUDA kernels and library differences may prevent bitwise-identical results.
- Do not treat the seven-model comparison as an evaluation of full object detection architectures.

## Third-Party Implementations and Attribution

Vision Mamba Tiny is obtained from the official [Vision Mamba repository](https://github.com/hustvl/Vim). The external implementation is acknowledged separately in [third_party/README.md](third_party/README.md). The original model implementations and libraries remain subject to their respective licenses.

The MixedWM38 dataset is credited to its original authors. Dataset citation, source links and licensing conditions are provided in the [shared dataset documentation](../../data/README.md). Preprocessing and experimental code do not override the original data owner's rights.
