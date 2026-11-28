# v12 — controls and diagnostics for the corrected protocol: results

Every number is in `v12_results.json`. The reported run (v11) is unchanged.

## 1. Control models

Twenty-five splits of v11, corrected repeated-CV t-test with n_train = 179.2 and n_test = 44.8, Holm over the two contrasts.

Consistency check: the unmodified model through v12's path gives 0.641892 on split r0k0; v11 has 0.641892. AUC identical: True; scores identical: True.

Length of a qubit's Bloch vector at the readout, trained models on the evaluation samples: without the ring 0.999999 to 1.000001 over the 25 splits (1 = not entangled); with the ring, on the one split where the classifier was trained again, mean 0.466 (0.077 to 0.811).

| Model | Mean AUC | SD | Diff. vs classifier | 95% CI | p | Holm (2) | MDE 80% | Splits above / below |
|---|---|---|---|---|---|---|---|---|
| Variational classifier (v11) | 0.7318 | 0.0882 | reference | | | | | |
| Circuit without the entangling ring | 0.6797 | 0.1046 | -0.0521 | -0.140 to +0.035 | 0.2309 | 0.4619 | 0.124 | 7 / 18 |
| Random projection in place of the circuit | 0.7020 | 0.1030 | -0.0298 | -0.140 to +0.080 | 0.5815 | 0.5815 | 0.156 | 10 / 15 |
| Classical twin (v11), for orientation | 0.7184 | 0.1129 | | | | | | |

## 2. Kernel matrices

26 matrices. 7800 entries compared with v06's circuit: largest difference 8.9e-16. The support-vector machine of the reported run, refitted on these matrices, gives the stored scores to within 1.3e-14; AUC identical in all: True.

Mean over the 25 training matrices of the cross-validation (range in brackets); the diagonal is 1. The last column is the quantum kernel of the same samples with the inputs in [0, π], the interval of the original protocol; no model was fitted on it.

| Quantity | Quantum kernel | RBF kernel of the same split | Quantum kernel, inputs in [0, π] |
|---|---|---|---|
| Off-diagonal entries, mean | 0.0700 (0.0441 to 0.1127) | 0.6054 (0.2340 to 0.8559) | 0.0314 (0.0237 to 0.0486) |
| Off-diagonal entries, SD | 0.0936 (0.0660 to 0.1468) | 0.1598 (0.0950 to 0.2526) | 0.0450 (0.0288 to 0.0721) |
| Off-diagonal entries, median | 0.0367 (0.0229 to 0.0602) | 0.6026 (0.1810 to 0.8755) | 0.0182 (0.0150 to 0.0247) |
| Off-diagonal entries, 95th percentile | 0.2559 (0.1603 to 0.4418) | 0.8637 (0.6548 to 0.9724) | 0.1018 (0.0704 to 0.1809) |
| Share of off-diagonal entries below 0.1 | 0.793 (0.649 to 0.895) | 0.083 (0.000 to 0.313) | 0.950 (0.874 to 0.981) |
| Mean entry, case with case | 0.0766 (0.0453 to 0.1318) | 0.6263 (0.2590 to 0.8679) | 0.0333 (0.0237 to 0.0553) |
| Mean entry, control with control | 0.0588 (0.0379 to 0.0909) | 0.5668 (0.1993 to 0.8427) | 0.0295 (0.0239 to 0.0400) |
| Mean entry, case with control | 0.0566 (0.0371 to 0.0906) | 0.5631 (0.1833 to 0.8323) | 0.0274 (0.0213 to 0.0403) |
| Largest eigenvalue | 17.1 (10.6 to 29.7) | 112.0 (47.6 to 154.0) | 7.6 (5.4 to 12.7) |
| Second eigenvalue | 7.76 (4.80 to 10.48) | 11.03 (5.01 to 20.41) | 3.79 (2.35 to 6.10) |
| Median eigenvalue | 0.6617 (0.4542 to 0.8111) | 0.0194 (0.0000 to 0.0775) | 0.8741 (0.7838 to 0.9269) |
| Smallest eigenvalue | 0.0336 (0.0053 to 0.0678) | 0.0001 (0.0000 to 0.0004) | 0.1282 (0.0389 to 0.2512) |
| Share of the trace in the largest eigenvalue | 0.095 (0.059 to 0.166) | 0.625 (0.267 to 0.860) | 0.042 (0.030 to 0.071) |
| Participation ratio of the spectrum | 56.4 (25.2 to 84.4) | 3.8 (1.3 to 10.1) | 117.6 (77.0 to 143.5) |
| Eigenvalues that hold 90% of the trace | 111 (89 to 128) | 13 (3 to 35) | 137 (123 to 145) |

Training matrices of 178 to 180 samples. Two random six-qubit states have a mean fidelity of 1/64 = 0.0156. Width of the RBF kernel chosen in the splits: {'0.1': 8, 'auto': 8, '1.0': 5, 'scale': 4}.

Final training run (224 samples): off-diagonal mean 0.0700 (RBF 0.8605; inputs in [0, π] 0.0317), participation ratio 52.2 (RBF 1.3; inputs in [0, π] 129.0).

## 3. Selected probes

Sixteen probes per split, 25 splits; the probes are those of the reported run: True.

| Quantity | Value |
|---|---|
| Distinct probes selected in at least one split | 66 |
| Selected in all 25 splits | 1 |
| Selected in 20 or more | 3 |
| Selected in 13 or more | 11 |
| Selected in one split only | 22 |
| Probes shared by two splits, mean (range) | 7.8 (3 to 14) of 16 |
| Jaccard index of two splits, mean (range) | 0.330 (0.103 to 0.778) |
| Shared with the 16 of the final training run, mean (range) | 10.0 (6 to 13) |

The 16 probes of the final training run, strongest first:

| Probe | Gene symbol | F | Selected in CV splits (of 25) |
|---|---|---|---|
| A_23_P426021 | SEL1L3 | 34.4 | 25 |
| A_23_P160618 | SH2D2A | 23.5 | 24 |
| A_23_P102000 | CXCR4 | 21.6 | 23 |
| A_23_P254498 | RANGRF | 20.4 | 18 |
| A_23_P201731 | TRAF5 | 19.2 | 17 |
| A_32_P184937 | – | 19.1 | 16 |
| A_23_P154605 | SULF2 | 19.1 | 18 |
| A_23_P68486 | C20orf108 | 19.0 | 16 |
| A_23_P42375 | RAB32 | 18.3 | 15 |
| A_23_P215525 | OSBPL3 | 18.2 | 14 |
| A_23_P207911 | TRPV2 | 18.1 | 13 |
| A_23_P150789 | PRSS23 | 17.2 | 10 |
| A_23_P91991 | OXNAD1 | 17.1 | 10 |
| A_23_P1585 | ESRRA | 17.0 | 11 |
| A_24_P395415 | – | 17.0 | 11 |
| A_23_P211631 | FBLN1 | 17.0 | 10 |

The gene symbols are those of the platform table of GEO (GPL6480); a probe without a symbol has none there.

## 4. Without the follow-up biopsies

The mycophenolate study contributes 46 skin biopsies taken before the treatment and 84 taken 6 to 24 months later (66 in the training pool, 18 in the held-out set). The follow-up biopsies are every sample that can have been taken under that treatment; the metadata do not allow a narrower list. Without them the cases are 144 instead of 228 (skin cases 69 instead of 153), the controls stay 52, the training pool has 158 samples and the held-out set 38.

- **Retrained**: the main experiment of v11 on the same 25 splits and the same held-out split, with the follow-up biopsies removed from both sides; same code, seeds and tuning. Stages 3 to 6 stay as in v11.
- **Re-scored**: the models of v11, trained with the follow-up biopsies, scored on the other samples only.

| Model | CV AUC, all samples (v11) | CV AUC, retrained without | CV AUC, re-scored without | Held-out, all | Held-out, retrained | Held-out, re-scored |
|---|---|---|---|---|---|---|
| VQC | 0.7318 ± 0.0882 | 0.6713 ± 0.1272 | 0.7331 ± 0.0875 | 0.6832 | 0.5774 | 0.6505 |
| Quantum kernel | 0.6688 ± 0.1312 | 0.5950 ± 0.1094 | 0.6555 ± 0.1394 | 0.5737 | 0.6532 | 0.5387 |
| MLP | 0.7184 ± 0.1129 | 0.6985 ± 0.1028 | 0.6950 ± 0.1124 | 0.7552 | 0.5953 | 0.7444 |
| RBF SVM | 0.7484 ± 0.0895 | 0.6898 ± 0.0922 | 0.7272 ± 0.0935 | 0.7111 | 0.6094 | 0.6498 |
| XGBoost | 0.7431 ± 0.0930 | 0.7194 ± 0.1191 | 0.7264 ± 0.0903 | 0.6869 | 0.5892 | 0.6835 |
| L1 logistic regression | 0.6745 ± 0.0891 | 0.6906 ± 0.0990 | 0.6584 ± 0.0878 | 0.7172 | 0.5623 | 0.6869 |

CV AUC: mean ± SD of the 25 per-split values. Held-out set: 45 cases and 11 controls, 27 cases without the follow-up biopsies; the two neural models are the mean of five seeds.

The six comparisons, retrained without the follow-up biopsies (corrected test with n_train = 126.4 and n_test = 31.6):

| Pair | Mean diff., all samples | Mean diff., without | 95% CI | p | Holm (6) | MDE 80% |
|---|---|---|---|---|---|---|
| Quantum kernel − XGBoost | -0.0743 | -0.1244 | -0.261 to +0.012 | 0.0723 | 0.4339 | 0.193 |
| Quantum kernel − RBF SVM | -0.0796 | -0.0948 | -0.218 to +0.029 | 0.1259 | 0.6297 | 0.175 |
| VQC − Quantum kernel | +0.0630 | +0.0763 | -0.077 to +0.229 | 0.3141 | 1.0000 | 0.217 |
| VQC − XGBoost | -0.0113 | -0.0481 | -0.182 to +0.086 | 0.4670 | 1.0000 | 0.190 |
| VQC − MLP | +0.0134 | -0.0272 | -0.124 to +0.069 | 0.5667 | 1.0000 | 0.137 |
| VQC − RBF SVM | -0.0166 | -0.0185 | -0.130 to +0.093 | 0.7348 | 1.0000 | 0.158 |

The six comparisons, re-scored without the follow-up biopsies (test and correction factor of v11):

| Pair | Mean diff., all samples | Mean diff., without | 95% CI | p | Holm (6) | MDE 80% |
|---|---|---|---|---|---|---|
| Quantum kernel − XGBoost | -0.0743 | -0.0708 | -0.223 to +0.081 | 0.3468 | 1.0000 | 0.215 |
| Quantum kernel − RBF SVM | -0.0796 | -0.0716 | -0.214 to +0.071 | 0.3105 | 1.0000 | 0.202 |
| VQC − Quantum kernel | +0.0630 | +0.0775 | -0.065 to +0.220 | 0.2735 | 1.0000 | 0.202 |
| VQC − XGBoost | -0.0113 | +0.0067 | -0.092 to +0.105 | 0.8896 | 1.0000 | 0.140 |
| VQC − MLP | +0.0134 | +0.0380 | -0.061 to +0.137 | 0.4373 | 1.0000 | 0.141 |
| VQC − RBF SVM | -0.0166 | +0.0059 | -0.088 to +0.100 | 0.8975 | 1.0000 | 0.132 |

Out-of-fold scores of a repeat taken together, mean of the five repeats (as in the per-tissue table of v11):

| Model | All tissues, all samples | All tissues, retrained | All tissues, re-scored | Skin, all samples | Skin, retrained | Skin, re-scored |
|---|---|---|---|---|---|---|
| VQC | 0.6971 | 0.6570 | 0.6952 | 0.7796 | 0.7061 | 0.7769 |
| Quantum kernel | 0.6477 | 0.5711 | 0.6442 | 0.6976 | 0.5852 | 0.6986 |
| MLP | 0.7222 | 0.6855 | 0.7019 | 0.8364 | 0.7906 | 0.8045 |
| RBF SVM | 0.7381 | 0.6893 | 0.7214 | 0.8123 | 0.7810 | 0.7791 |
| XGBoost | 0.7418 | 0.7124 | 0.7224 | 0.8251 | 0.8349 | 0.7957 |
| L1 logistic regression | 0.6722 | 0.6916 | 0.6586 | 0.7833 | 0.7658 | 0.7529 |
| Tissue only (baseline) | 0.5722 | 0.5021 | 0.4814 | 0.4772 | 0.4630 | 0.4746 |

The tissue-only rule scores a sample by the case fraction of its tissue in the training part of its fold; within one tissue the score differs only from fold to fold.

