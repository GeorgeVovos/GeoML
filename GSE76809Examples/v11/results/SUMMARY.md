# v11 — corrected protocol: results

## Data

280 samples from 130 patients; 34 control patients.

| Tissue | Cases (patients) | Controls (patients) |
|---|---|---|
| blood | 42 (36) | 12 (10) |
| oesophagus | 33 (16) | 13 (7) |
| skin | 153 (44) | 27 (17) |

## Cross-validation (25 of 25 patient-grouped splits)

| Model | Mean AUC | SD | Range of the 5 repeat means | Accuracy | F1 |
|---|---|---|---|---|---|
| RBF SVM | 0.748 | 0.089 | 0.729–0.765 | 0.721 | 0.809 |
| XGBoost | 0.743 | 0.093 | 0.697–0.783 | 0.780 | 0.859 |
| VQC | 0.732 | 0.088 | 0.693–0.770 | 0.787 | 0.867 |
| MLP | 0.718 | 0.113 | 0.667–0.754 | 0.730 | 0.814 |
| L1 logistic regression | 0.674 | 0.089 | 0.636–0.712 | 0.621 | 0.722 |
| Quantum kernel | 0.669 | 0.131 | 0.572–0.703 | 0.729 | 0.800 |

### Comparisons (corrected repeated-CV t-test)

| Pair | Mean diff | 95% CI | p | Holm (6) | Holm (8) | Std. effect | MDE 80% |
|---|---|---|---|---|---|---|---|
| Quantum kernel − XGBoost | -0.074 | -0.223 to +0.074 | 0.3117 | 1.0000 | 1.0000 | -0.56 | 0.210 |
| Quantum kernel − RBF SVM | -0.080 | -0.217 to +0.057 | 0.2425 | 1.0000 | 1.0000 | -0.65 | 0.194 |
| VQC − Quantum kernel | +0.063 | -0.078 to +0.204 | 0.3657 | 1.0000 | 1.0000 | +0.50 | 0.200 |
| VQC − XGBoost | -0.011 | -0.107 to +0.085 | 0.8102 | 1.0000 | 1.0000 | -0.13 | 0.136 |
| VQC − MLP | +0.013 | -0.077 to +0.104 | 0.7635 | 1.0000 | 1.0000 | +0.16 | 0.129 |
| VQC − RBF SVM | -0.017 | -0.110 to +0.076 | 0.7157 | 1.0000 | 1.0000 | -0.20 | 0.132 |
| VQC − L1 logistic regression | +0.057 | -0.012 to +0.126 | 0.0995 | – | 0.7960 | +0.92 | 0.098 |
| Quantum kernel − L1 logistic regression | -0.006 | -0.158 to +0.146 | 0.9388 | – | 1.0000 | -0.04 | 0.215 |

### AUC within each tissue (pooled out-of-fold scores, mean over repeats)

| Model | All | Blood | Oesophagus | Skin |
|---|---|---|---|---|
| VQC | 0.697 | 0.661 | 0.579 | 0.780 |
| Quantum kernel | 0.648 | 0.608 | 0.587 | 0.698 |
| MLP | 0.722 | 0.709 | 0.541 | 0.836 |
| RBF SVM | 0.738 | 0.745 | 0.592 | 0.812 |
| XGBoost | 0.742 | 0.747 | 0.558 | 0.825 |
| L1 logistic regression | 0.672 | 0.612 | 0.575 | 0.783 |
| Tissue only (baseline) | 0.572 | 0.488 | 0.463 | 0.477 |

## Held-out set (56 samples, 11 controls)

| Model | AUC | 95% CI | Accuracy | F1 | Time (s) |
|---|---|---|---|---|---|
| MLP | 0.755 (SD 0.070 over 5 seeds) | 0.463–0.872 | 0.807 | 0.879 | 1.7 |
| L1 logistic regression | 0.717 | 0.533–0.883 | 0.607 | 0.711 | 0.1 |
| RBF SVM | 0.711 | 0.533–0.869 | 0.679 | 0.780 | 0.4 |
| XGBoost | 0.687 | 0.444–0.893 | 0.821 | 0.889 | 5.5 |
| VQC | 0.683 (SD 0.031 over 5 seeds) | 0.422–0.848 | 0.782 | 0.861 | 1441.0 |
| Quantum kernel | 0.574 | 0.390–0.741 | 0.696 | 0.813 | 2457.2 |

McNemar (seed-0 predictions): VQC vs MLP p = 0.774; VQC vs XGBoost p = 0.289; Quantum kernel vs RBF SVM p = 1.000

## Learning curve (held-out AUC, mean of 3 subsets)

| Model | 10% (n=22) | 20% (n=45) | 30% (n=67) | 50% (n=112) | 75% (n=168) | 100% (n=224) |
|---|---|---|---|---|---|---|
| VQC | 0.525 | 0.649 | 0.699 | 0.619 | 0.681 | 0.686 |
| Quantum kernel | – | – | 0.706 | 0.554 | 0.714 | 0.574 |
| MLP | 0.548 | 0.690 | 0.672 | 0.651 | 0.746 | 0.787 |
| RBF SVM | 0.528 | 0.613 | 0.657 | 0.627 | 0.749 | 0.711 |
| XGBoost | 0.500 | 0.613 | 0.620 | 0.557 | 0.731 | 0.687 |
| L1 logistic regression | 0.587 | 0.622 | 0.638 | 0.603 | 0.710 | 0.717 |

## Sample efficiency (v08 design; held-out AUC, mean over 20 subsamples, 95% CI)

| Model | 10 per class | 20 per class |
|---|---|---|
| VQC | 0.582 (0.551–0.616) | 0.595 (0.556–0.635) |
| MLP | 0.582 (0.546–0.622) | 0.612 (0.573–0.651) |
| RBF SVM | 0.579 (0.538–0.624) | 0.618 (0.575–0.658) |
| XGBoost | 0.564 (0.524–0.607) | 0.607 (0.564–0.648) |
| L1 logistic regression | 0.573 (0.536–0.612) | 0.607 (0.566–0.646) |

VQC − MLP at 10 per class: +0.001; the MLP is ahead on 8 of 20 subsamples (Wilcoxon p = 0.841).

VQC − MLP at 20 per class: -0.017; the MLP is ahead on 13 of 20 subsamples (Wilcoxon p = 0.090).

## Encoding ablation (25 splits)

| Encoding | Mean AUC | SD | Diff. vs reference | 95% CI | Holm (4) |
|---|---|---|---|---|---|
| data_reuploading | 0.732 | 0.088 | – | – | – |
| dense_angle | 0.726 | 0.100 | -0.006 | -0.110 to +0.098 | 1.0000 |
| reuploading_frozen | 0.697 | 0.130 | – | – | – |
| projection_once | 0.697 | 0.134 | – | – | – |
| projection_once_frozen | 0.692 | 0.110 | – | – | – |
| amplitude | 0.692 | 0.122 | -0.040 | -0.186 to +0.106 | 1.0000 |
| iqp | 0.668 | 0.103 | -0.064 | -0.175 to +0.047 | 0.9617 |
| angle | 0.645 | 0.113 | -0.087 | -0.235 to +0.062 | 0.9617 |

Range of the original five: 0.087 (0.98 reference SDs).

| 2x2 effect | Mean | 95% CI | p | Holm (3) |
|---|---|---|---|---|
| learned_vs_frozen | +0.020 | -0.065 to +0.104 | 0.6337 | 1.0000 |
| every_layer_vs_once | +0.020 | -0.060 to +0.100 | 0.6065 | 1.0000 |
| interaction | +0.030 | -0.133 to +0.192 | 0.7116 | 1.0000 |

## Where the drop comes from (decompose_fast.py: fast models, 5x5 CV on all samples)

| Labels | Splits | Eval. samples sharing a patient | XGBoost | RBF SVM | L1 logistic regression | MLP |
|---|---|---|---|---|---|---|
| thesis_266 (38 controls) | per sample | 74% | 0.914 | 0.837 | 0.841 | 0.861 |
| thesis_266 (38 controls) | per patient | 0% | 0.860 | 0.819 | 0.829 | 0.821 |
| v11_280 (52 controls) | per sample | 71% | 0.849 | 0.832 | 0.810 | 0.855 |
| v11_280 (52 controls) | per patient | 0% | 0.791 | 0.801 | 0.767 | 0.805 |

The main cross-validation above uses only the 224-sample training pool; the same models on all 280 samples (last row) score 0.05 to 0.09 higher. With 34 control patients, which patients are held out moves the level that much.

Consistency check (v09 model, reference encoding = v06 VQC on split r0k0): identical (0.6419 / 0.6419).
