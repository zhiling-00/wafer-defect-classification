# Third-Party Model Implementations

## Vision Mamba (Vim)

The Vision Mamba Tiny (Vim-Tiny) implementation used in the model comparison experiment is obtained from the official Vision Mamba repository.

- **Model:** Vision Mamba Tiny (Vim-Tiny)
- **Official repository:** [https://github.com/hustvl/Vim](https://github.com/hustvl/Vim)
- **License:** Apache License 2.0
- **Publication:** ICML 2024

### Usage in This Research

Vision Mamba is included as a baseline architecture for semiconductor wafer defect classification. The original implementation is adapted to accept two-channel wafer map inputs and the corresponding number of defect classes.

The model is trained from scratch without pretrained weights, as specified in the model comparison implementation.

The external Vision Mamba source code is not claimed as an original contribution of this research.

### Installation

Clone the official repository using:

```bash
git clone https://github.com/hustvl/Vim.git
```

Refer to the official repository for installation instructions and dependency requirements. Update the Vision Mamba source directory in the experiment scripts accordingly.

For exact reproducibility, use the same repository revision as the original experimental implementation.

### Citation

L. Zhu, B. Liao, Q. Zhang, X. Wang, W. Liu, and X. Wang, "Vision Mamba: Efficient Visual Representation Learning with Bidirectional State Space Model," International Conference on Machine Learning (ICML), 2024.

All rights and applicable licensing conditions for the original implementation remain with the respective authors and copyright holders.
