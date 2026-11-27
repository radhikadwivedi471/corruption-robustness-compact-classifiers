# A Controlled Multi-Seed Benchmark of Corruption Robustness, Calibration, and Stability in Compact Classifiers

A controlled experimental study evaluating how corruption-aware training affects the robustness, calibration, and prediction stability of compact neural network classifiers.

## Overview

Deep learning models often perform well on clean images but may experience performance degradation when test images contain noise, blur, brightness changes, or other visual distortions.

This project investigates whether training neural networks with synthetic image corruptions improves their ability to handle such distribution shifts.

The study compares two compact neural architectures — **CompactMLP and CompactCNN** — under clean and corruption-aware training conditions, alongside three classical machine learning baselines.

Experiments are conducted on the MNIST handwritten digit dataset using a controlled multi-seed evaluation protocol.

## Research Objectives

- Evaluate the effect of corruption-aware training on classification robustness.
- Compare performance on corruptions seen during training and unseen during training.
- Study how model performance changes across different corruption severity levels.
- Evaluate model calibration and prediction stability under distribution shifts.
- Compare the behavior of compact MLP and CNN architectures.

## Experimental Setup

| Component | Description |
|---|---|
| Dataset | MNIST |
| Image size | 28 × 28 grayscale |
| Number of classes | 10 |
| Training/Validation split | 51,000 / 9,000 |
| Repeated splits | 15 seeds |
| Neural architectures | CompactMLP, CompactCNN |
| Optimizer | AdamW |
| Training budget | 2,000 updates per neural model |
| Augmentation probability | 0.5 |
| Evaluation | Clean and corrupted test images |

The official 10,000-image MNIST test set is reserved for final evaluation.

## Models Compared

**Neural Networks**
- CompactMLP — 235,146 trainable parameters.
- CompactCNN — 207,018 trainable parameters.

Both architectures are evaluated under:
- Clean training
- Corruption-aware training

**Classical Baselines**
- Logistic Regression
- RBF Support Vector Machine (SVM)
- Random Forest

Classical baselines are trained on clean data and serve as contextual reference models.

## Corruption Types

Eight parameterized corruption operators are used, divided into two groups.

### Seen Corruptions

These four corruptions are used during corruption-aware training:

- Gaussian Noise
- Gaussian Blur
- Brightness
- Contrast Enhancement

### Unseen Corruptions

These four corruptions are held out during training and used only for testing:

- Horizontal Motion Blur
- Salt-and-Pepper Noise
- Pixel Dropout
- Pixelation

Each corruption is evaluated at four severity levels.

## Evaluation Metrics

The study evaluates model performance using:

- **Accuracy:** Fraction of correctly classified images.
- **Macro-F1 Score:** Classification performance averaged across all ten classes.
- **Expected Calibration Error (ECE):** Measures the difference between model confidence and actual prediction accuracy.
- **Prediction Flip Rate:** Measures how frequently predictions change when clean images are replaced with corrupted versions.

Paired statistical analysis is also performed across the 15 seeds using Wilcoxon signed-rank tests with Holm-Bonferroni correction.

## Key Findings

### 1. Improved Corruption Robustness

Corruption-aware training improves overall corrupted Macro-F1 for both neural architectures.

| Architecture | Clean Training | Corruption-Aware Training | Improvement |
|---|---:|---:|---:|
| CompactMLP | 0.8796 | 0.9391 | +5.95 pp |
| CompactCNN | 0.8716 | 0.9202 | +4.86 pp |

### 2. Seen vs. Unseen Corruptions

- Corruption-aware CNN achieves higher Macro-F1 on seen corruptions.
- Corruption-aware MLP performs better on unseen corruptions.
- CNN shows negative transfer under horizontal motion blur.

### 3. Better Calibration and Prediction Stability

For CompactMLP:

- Mean condition-wise ECE decreases from **0.0450 to 0.0157**.
- Prediction flip rate decreases from **10.31% to 4.50%**.

These results indicate improved confidence calibration and prediction consistency under the evaluated corruptions.

## Visual Results

The following figures present the experimental findings.

1. [Figure 1 – Overall Corruption Robustness](figures/figure_1_overall_robustness.pdf)
2. [Figure 2 – Seen vs. Unseen Corruption Comparisons](figures/figure_2_seen_unseen_comparisons.pdf)
3. [Figure 3 – Corruption Severity Analysis](figures/figure_3_corruption_severity.pdf)
4. [Figure 4 – Blur Corruption Examples](figures/figure_4_blur_examples.pdf)
5. [Figure 5 – Calibration and Prediction Stability](figures/figure_5_calibration_and_stability.pdf)

## Repository Structure

```text
corruption-robustness-compact-classifiers/
│
├── README.md
├── paper.pdf
├── benchmark.ipynb
│
└── figures/
    ├── figure_1_overall_robustness.pdf
    ├── figure_2_seen_unseen_comparisons.pdf
    ├── figure_3_corruption_severity.pdf
    ├── figure_4_blur_examples.pdf
    └── figure_5_calibration_and_stability.pdf
```

## Reproducibility

Experiments were conducted in a Kaggle environment using:

- Python 3.13.16
- PyTorch
- Scikit-learn
- NumPy
- SciPy
- NVIDIA Tesla T4 GPU

The experimental notebook is provided as `benchmark.ipynb`.

## Limitations

- Experiments are restricted to the MNIST handwritten digit dataset.
- Only two compact neural architectures are evaluated.
- Corruptions are implemented using parameterized synthetic operators.
- Severity levels are not perceptually normalized.
- The study uses a fixed augmentation probability and training budget.
- Repeated splits share the same underlying MNIST dataset.

## Conclusion

The experiments show that corruption-aware training can improve the robustness, calibration, and prediction stability of compact neural classifiers.

However, improvements on seen corruptions do not always transfer equally to unseen corruptions. The differences between MLP and CNN performance highlight the importance of evaluating models across multiple corruption types and severity levels rather than relying only on clean test accuracy.

---

**Author:** Radhika Dwivedi  
**Department:** Artificial Intelligence and Data Sciences  
**Institution:** Indira Gandhi Delhi Technical University for Women (IGDTUW), New Delhi, India
