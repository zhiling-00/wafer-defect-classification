# Mamba Architecture Experiment

This experiment investigates the design of a geometry-aware CNN–Mamba architecture for wafer defect classification. It examines how standard Mamba scanning, wafer-aware radial scanning, sequential and parallel arrangements, and explicit wafer geometry affect classification performance.

The experiment consists of two stages: architecture-specific hyperparameter optimization and multi-seed architecture evaluation. The selected architecture, `geometry_parallel_4`, is subsequently used as the proposed model in the seven-model comparison experiment.

## Repository Structure

```text
mamba_experiment/
├── code/
│   ├── stage1_random_search.py
│   ├── stage2_architecture_ablation.py
│   └── notebooks/
├── results/
│   ├── stage1_hyperparameter_search/
│   │   └── <architecture>/
│   │       ├── search_results.csv
│   │       ├── best_configuration.json
│   │       └── trial_plan.json
│   └── stage2_architecture_ablation/
│       ├── checkpoints/
│       ├── results_seed_123.csv
│       └── results_seed_123.json
└── README.md
```

The source code is separated from the experimental outputs. Stage 1 results are organized by architecture, while Stage 2 results are organized by training seed.

## Experimental Methodology

### Stage 1: Random Search for Hyperparameter Optimization

Each of the 11 candidate architectures is assigned 20 randomly sampled hyperparameter configurations. The applicable search space includes CNN channel size, Mamba embedding dimension, number of radial sectors, dropout rate, and learning rate.

| Setting                 | Value                                                    |
| ----------------------- | -------------------------------------------------------- |
| Number of architectures | 11                                                       |
| Trials per architecture | 20                                                       |
| Planned total trials    | 220                                                      |
| Search seed             | 100                                                      |
| Training seed           | 42                                                       |
| Maximum epochs          | 20                                                       |
| Batch size              | 128                                                      |
| Early stopping patience | 4 epochs                                                 |
| Optimizer               | AdamW                                                    |
| Learning rate scheduler | Cosine annealing                                         |
| Selection criterion     | Validation Macro-F1 (validation accuracy as tie-breaker) |

The test set is not evaluated during hyperparameter search. The selected configuration for each architecture is saved in `best_configuration.json` and passed to Stage 2.

### Stage 2: Architecture Ablation Study

Each architecture is initialized and trained from scratch using its selected hyperparameters. The best checkpoint is selected according to validation Macro-F1, restored, and evaluated on the test set. All architectures use the same predefined dataset split and dual-channel input representation: the original wafer map and the Soft Adaptive OPTICS map. The evaluation was conducted using`seed 123`in this Stage 2.

## Evaluated Architectures

| ID | Architecture identifier        | Description                                                             |
| -- | ------------------------------ | ----------------------------------------------------------------------- |
| 1  | `dual_cnn`                   | Dual-branch CNN without Mamba                                           |
| 2  | `dual_mamba`                 | Dual-branch CNN with standard Mamba                                     |
| 3  | `radial`                     | Dual-branch CNN with radial Mamba                                       |
| 4  | `sequential_standard_radial` | Sequential standard followed by radial Mamba                            |
| 5  | `sequential_radial_standard` | Sequential radial followed by standard Mamba                            |
| 6  | `parallel_2`                 | One parallel standard–radial hybrid block                              |
| 7  | `parallel_4`                 | Two stacked parallel standard–radial hybrid blocks                     |
| 8  | `geometry_standard_radial`   | Geometry-aware sequential standard–radial Mamba                        |
| 9  | `geometry_radial_standard`   | Geometry-aware sequential radial–standard Mamba                        |
| 10 | `geometry_parallel_2`        | Geometry-aware parallel Mamba with one hybrid block                     |
| 11 | `geometry_parallel_4`        | **Proposed geometry-aware parallel Mamba with two hybrid blocks** |

## Selected Proposed Architecture

The selected model is **`geometry_parallel_4`**, a geometry-aware dual-branch CNN with parallel standard–radial Mamba. Its main components are:

- Separate residual CNN branches for the original wafer map and Soft Adaptive OPTICS map, followed by feature fusion.
- Wafer geometry encoding using normalized radial distance, sine and cosine of the angular position, and a circular wafer mask.
- Two stacked hybrid Mamba blocks, each containing one standard Mamba module and one radial Mamba module.
- Four radial scan orders per radial module, with shared module weights across the scan orders.
- Adaptive gated fusion of standard and radial sequence features.
- Geometry-masked global pooling and a linear classification head.

The model contains four Mamba modules in total and is identified as `proposed` in the subsequent seven-model comparison script.

## Evaluation Metrics and Outputs

The Stage 2 evaluation records accuracy, macro precision, macro recall, macro-F1, weighted F1, macro and micro ROC-AUC, loss, trainable parameter count, best epoch, and elapsed experiment time. The retained result files contain the available numerical measurements and configurations. The training script can also generate checkpoints and detailed evaluation artifacts; their inclusion depends on the retained outputs.

Stage 1 files:

| File                        | Description                                        |
| --------------------------- | -------------------------------------------------- |
| `search_results.csv`      | Trial-level validation results and hyperparameters |
| `best_configuration.json` | Selected hyperparameters and validation metrics    |
| `trial_plan.json`         | Sampled configurations and random seeds            |

## Reproducing the Experiments

The scripts were developed for a Kaggle environment with CUDA-enabled PyTorch and a compatible `mamba-ssm` installation. The supplied notebook uses Python 3.11. Other required packages include NumPy, pandas, matplotlib, scikit-learn and openpyxl.

Both scripts expect the following preprocessed dataset structure:

```text
model_ablation_dataset/
├── original/
│   └── original_wafer_maps.npy
├── soft_optics/
│   └── soft_optics_maps_s2.npy
├── labels.npy
├── split_indices.npz
└── metadata.json
```

Obtain the preprocessed dataset from the original experiment environment. Update `PREPROCESSED_DIR` in both scripts to point to its extracted location. If using the provided Kaggle notebooks, update the script and environment archive paths as necessary.

From the `mamba_experiment/` directory, configure `SELECTED_ARCHITECTURE` in the Stage 1 script, update `SEARCH_ROOT` if needed, and run:

```bash
python code/stage1_random_search.py
```

Repeat for the 11 architecture identifiers. Then update `BEST_CONFIG_DIR` in the Stage 2 script to point to the Stage 1 configuration directories, set `OUTPUT_ROOT` to a writable directory, and select the desired `SEED` (123 to reproduce the retained run):

```bash
python code/stage2_architecture_ablation.py
```

Repeat with the original seed list to reproduce the multi-seed evaluation. Exact numerical replication may depend on the hardware, package versions, and nondeterministic CUDA operations. The original scripts use Kaggle-specific paths and output naming; these may differ from the reorganized repository layout.
