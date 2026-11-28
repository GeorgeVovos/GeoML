# v14 — what a second review left open: results

Every number is in `v14_results.json`. The reported run (v11) is unchanged. v14 was designed after the results of v11, v12 and v13 were known; it is an additional analysis and replaces no reported number.

Tasks done: 620 of 620.

## 1. Stages 3 to 6 inside the splits

Twenty-five splits of v11; corrected repeated-CV t-test with n_train = 179.2 and n_test = 44.8; Holm over six. reported: every stage as in v11. 8–11 nested: the run of v13. 3–6 in the split: stages 3 to 6 fitted on the training part of the split, the rest as in v11. all nested: stages 3 to 6 and 8 to 11 fitted inside the inner splits as well.

Mean AUC of the 25 splits (held-out AUC in brackets; the two neural models: mean of five seeds):

| Model | reported (v11) | 8–11 nested (v13) | 3–6 in the split | all nested |
|---|---|---|---|---|
| Variational quantum classifier | 0.7318 (0.6832) | 0.7096 (0.6525) | 0.6919 (0.6598) | 0.6869 (0.6554) |
| Quantum kernel | 0.6688 (0.5737) | 0.6763 (0.5879) | 0.6427 (0.6707) | 0.6576 (0.6747) |
| Neural network (twin of the classifier) | 0.7184 (0.7552) | 0.7195 (0.6574) | 0.7203 (0.7822) | 0.7134 (0.6545) |
| RBF support-vector machine | 0.7484 (0.7111) | 0.7591 (0.6929) | 0.7049 (0.6626) | 0.7264 (0.7980) |
| XGBoost | 0.7431 (0.6869) | 0.7400 (0.7071) | 0.7504 (0.7293) | 0.7449 (0.7475) |
| Logistic regression | 0.6745 (0.7172) | 0.6622 (0.7333) | 0.6885 (0.7414) | 0.6948 (0.7152) |

Stages 3 to 6 in the split against the reported run. Change of the AUC of each model over the 25 splits:

| Model | Mean change | 95% CI | p | Range | Splits higher / lower |
|---|---|---|---|---|---|
| Variational quantum classifier | -0.0398 | -0.168 to +0.088 | 0.5257 | -0.284 to +0.194 | 8 / 17 |
| Quantum kernel | -0.0261 | -0.212 to +0.160 | 0.7749 | -0.247 to +0.543 | 10 / 14 |
| Neural network (twin of the classifier) | +0.0019 | -0.105 to +0.109 | 0.9706 | -0.260 to +0.179 | 12 / 13 |
| RBF support-vector machine | -0.0434 | -0.167 to +0.081 | 0.4767 | -0.241 to +0.155 | 8 / 17 |
| XGBoost | +0.0073 | -0.097 to +0.111 | 0.8855 | -0.142 to +0.169 | 11 / 11 |
| Logistic regression | +0.0140 | -0.105 to +0.133 | 0.8098 | -0.250 to +0.257 | 14 / 10 |

Change of each of the six comparisons (the difference between two arms in this run minus the same difference in the other):

| Pair | Mean change | 95% CI | p |
|---|---|---|---|
| Quantum kernel − XGBoost | -0.0334 | -0.230 to +0.163 | 0.7282 |
| Quantum kernel − RBF SVM | +0.0173 | -0.171 to +0.205 | 0.8508 |
| VQC − Quantum kernel | -0.0137 | -0.159 to +0.131 | 0.8466 |
| VQC − XGBoost | -0.0472 | -0.200 to +0.105 | 0.5295 |
| VQC − MLP | -0.0418 | -0.185 to +0.101 | 0.5523 |
| VQC − RBF SVM | +0.0036 | -0.134 to +0.141 | 0.9572 |

All nested against stages 8 to 11 nested (v13): the effect of stages 3 to 6 when the rest is nested. Change of the AUC of each model over the 25 splits:

| Model | Mean change | 95% CI | p | Range | Splits higher / lower |
|---|---|---|---|---|---|
| Variational quantum classifier | -0.0227 | -0.164 to +0.119 | 0.7430 | -0.341 to +0.204 | 10 / 15 |
| Quantum kernel | -0.0186 | -0.177 to +0.140 | 0.8100 | -0.274 to +0.411 | 12 / 13 |
| Neural network (twin of the classifier) | -0.0061 | -0.119 to +0.106 | 0.9112 | -0.203 to +0.233 | 12 / 13 |
| RBF support-vector machine | -0.0328 | -0.173 to +0.107 | 0.6338 | -0.297 to +0.196 | 10 / 14 |
| XGBoost | +0.0049 | -0.096 to +0.106 | 0.9213 | -0.189 to +0.152 | 15 / 10 |
| Logistic regression | +0.0326 | -0.079 to +0.144 | 0.5513 | -0.101 to +0.267 | 14 / 10 |

Change of each of the six comparisons (the difference between two arms in this run minus the same difference in the other):

| Pair | Mean change | 95% CI | p |
|---|---|---|---|
| Quantum kernel − XGBoost | -0.0235 | -0.185 to +0.138 | 0.7656 |
| Quantum kernel − RBF SVM | +0.0141 | -0.162 to +0.190 | 0.8698 |
| VQC − Quantum kernel | -0.0041 | -0.184 to +0.176 | 0.9633 |
| VQC − XGBoost | -0.0276 | -0.179 to +0.124 | 0.7109 |
| VQC − MLP | -0.0166 | -0.122 to +0.088 | 0.7477 |
| VQC − RBF SVM | +0.0101 | -0.161 to +0.181 | 0.9044 |

All nested against the reported run. Change of the AUC of each model over the 25 splits:

| Model | Mean change | 95% CI | p | Range | Splits higher / lower |
|---|---|---|---|---|---|
| Variational quantum classifier | -0.0449 | -0.201 to +0.112 | 0.5591 | -0.375 to +0.201 | 11 / 14 |
| Quantum kernel | -0.0111 | -0.195 to +0.173 | 0.9014 | -0.270 to +0.543 | 12 / 13 |
| Neural network (twin of the classifier) | -0.0050 | -0.141 to +0.131 | 0.9403 | -0.213 to +0.292 | 11 / 14 |
| RBF support-vector machine | -0.0220 | -0.148 to +0.104 | 0.7217 | -0.297 to +0.193 | 13 / 12 |
| XGBoost | +0.0018 | -0.106 to +0.110 | 0.9721 | -0.176 to +0.159 | 15 / 10 |
| Logistic regression | +0.0203 | -0.083 to +0.123 | 0.6878 | -0.108 to +0.267 | 13 / 11 |

Change of each of the six comparisons (the difference between two arms in this run minus the same difference in the other):

| Pair | Mean change | 95% CI | p |
|---|---|---|---|
| Quantum kernel − XGBoost | -0.0130 | -0.202 to +0.176 | 0.8881 |
| Quantum kernel − RBF SVM | +0.0109 | -0.158 to +0.180 | 0.8954 |
| VQC − Quantum kernel | -0.0338 | -0.230 to +0.163 | 0.7261 |
| VQC − XGBoost | -0.0467 | -0.221 to +0.128 | 0.5857 |
| VQC − MLP | -0.0399 | -0.195 to +0.115 | 0.6006 |
| VQC − RBF SVM | -0.0229 | -0.222 to +0.176 | 0.8143 |

The six comparisons, 3–6 in the split:

| Pair | Mean diff., reported | Corrected p | Mean diff. | 95% CI | Corrected p | Holm (6) | Uncorrected p | Critical diff. | MDE 80% |
|---|---|---|---|---|---|---|---|---|---|
| Quantum kernel − XGBoost | -0.0743 | 0.3117 | -0.1078 | -0.211 to -0.004 | 0.0418 | 0.2507 | 0.0000 | 0.103 | 0.146 |
| Quantum kernel − RBF SVM | -0.0796 | 0.2425 | -0.0623 | -0.178 to +0.054 | 0.2785 | 1.0000 | 0.0064 | 0.116 | 0.164 |
| VQC − Quantum kernel | +0.0630 | 0.3657 | +0.0493 | -0.052 to +0.150 | 0.3249 | 1.0000 | 0.0123 | 0.101 | 0.143 |
| VQC − XGBoost | -0.0113 | 0.8102 | -0.0585 | -0.166 to +0.049 | 0.2743 | 1.0000 | 0.0060 | 0.108 | 0.153 |
| VQC − MLP | +0.0134 | 0.7635 | -0.0284 | -0.142 to +0.085 | 0.6099 | 1.0000 | 0.1766 | 0.113 | 0.160 |
| VQC − RBF SVM | -0.0166 | 0.7157 | -0.0130 | -0.115 to +0.089 | 0.7950 | 1.0000 | 0.4861 | 0.102 | 0.144 |

Smallest corrected p: 0.0418. Below 0.05 by the uncorrected test: 4 of six (reported run: 3).

The six comparisons, all nested:

| Pair | Mean diff., reported | Corrected p | Mean diff. | 95% CI | Corrected p | Holm (6) | Uncorrected p | Critical diff. | MDE 80% |
|---|---|---|---|---|---|---|---|---|---|
| Quantum kernel − XGBoost | -0.0743 | 0.3117 | -0.0873 | -0.183 to +0.008 | 0.0709 | 0.4256 | 0.0000 | 0.095 | 0.135 |
| Quantum kernel − RBF SVM | -0.0796 | 0.2425 | -0.0687 | -0.163 to +0.026 | 0.1469 | 0.7347 | 0.0005 | 0.095 | 0.134 |
| VQC − Quantum kernel | +0.0630 | 0.3657 | +0.0292 | -0.105 to +0.163 | 0.6559 | 1.0000 | 0.2362 | 0.134 | 0.189 |
| VQC − XGBoost | -0.0113 | 0.8102 | -0.0580 | -0.196 to +0.080 | 0.3936 | 1.0000 | 0.0280 | 0.138 | 0.195 |
| VQC − MLP | +0.0134 | 0.7635 | -0.0265 | -0.130 to +0.077 | 0.6002 | 1.0000 | 0.1656 | 0.103 | 0.146 |
| VQC − RBF SVM | -0.0166 | 0.7157 | -0.0395 | -0.200 to +0.121 | 0.6168 | 1.0000 | 0.1849 | 0.161 | 0.227 |

Smallest corrected p: 0.0709. Below 0.05 by the uncorrected test: 3 of six (reported run: 3).

What the stages give on the 25 training parts (mean, range):

- probes without a missing value in the training part: 10032 (9667 to 11166); in all 280 samples: 8,907;
- probes kept by the variance filter: 5016 (4833 to 5583); v11 keeps 4453; kept by both: 2891 (2704 to 3035);
- of the 16 selected probes, also selected in v11 on the same split: 8.0 (5 to 11);
- values of the evaluation folds that were missing in a selected probe and took the training median: 21 of 17920.

All nested: what the inner validation saw (means over the 25 splits):

| Model | Inner AUC of the chosen setting / stopping AUC | AUC on the evaluation fold | Splits with the setting of v11 |
|---|---|---|---|
| XGBoost | 0.7282 | 0.7449 | 2 |
| RBF support-vector machine | 0.7086 | 0.7264 | 0 |
| Logistic regression | 0.6629 | 0.6948 | 10 |
| Quantum kernel | 0.6204 | 0.6576 | 7 |
| Variational quantum classifier | 0.7392 | 0.6869 | – |
| Neural network (twin of the classifier) | 0.7522 | 0.7134 | – |

## 2. Paired comparison on the held-out set

Scores of the reported run on the 56 held-out samples of 25 patients (18 with cases, 7 controls). 2000 resamples of patients within their class; in each, the AUC of both arms on the same samples (neural models: mean of five seeds).

| Pair | Difference in AUC | 95% CI | Resamples above zero | Bootstrap p | Holm (6) |
|---|---|---|---|---|---|
| Quantum kernel − XGBoost | -0.1131 | -0.259 to +0.060 | 8.2% | 0.1720 | 0.6880 |
| Quantum kernel − RBF SVM | -0.1374 | -0.295 to +0.005 | 2.7% | 0.0540 | 0.3240 |
| VQC − Quantum kernel | +0.1095 | -0.021 to +0.229 | 94.8% | 0.1050 | 0.5250 |
| VQC − XGBoost | -0.0036 | -0.085 to +0.122 | 43.4% | 0.8720 | 1.0000 |
| VQC − MLP | -0.0719 | -0.202 to +0.036 | 11.6% | 0.2310 | 0.6930 |
| VQC − RBF SVM | -0.0279 | -0.176 to +0.107 | 37.6% | 0.7530 | 1.0000 |
| VQC − L1 logistic regression (not in the family of six) | -0.0339 | -0.148 to +0.061 | 25.1% | 0.5050 | – |
| Quantum kernel − MLP (not in the family of six) | -0.1814 | -0.346 to -0.030 | 0.9% | 0.0170 | – |
| Quantum kernel − L1 logistic regression (not in the family of six) | -0.1434 | -0.285 to -0.003 | 2.3% | 0.0460 | – |
| MLP − RBF SVM (not in the family of six) | +0.0440 | -0.052 to +0.140 | 82.3% | 0.3540 | – |
| MLP − XGBoost (not in the family of six) | +0.0683 | -0.075 to +0.237 | 80.8% | 0.3840 | – |
| MLP − L1 logistic regression (not in the family of six) | +0.0380 | -0.068 to +0.134 | 75.9% | 0.4810 | – |
| RBF SVM − XGBoost (not in the family of six) | +0.0242 | -0.115 to +0.184 | 61.3% | 0.7750 | – |
| RBF SVM − L1 logistic regression (not in the family of six) | -0.0061 | -0.103 to +0.080 | 43.5% | 0.8950 | – |
| XGBoost − L1 logistic regression (not in the family of six) | -0.0303 | -0.203 to +0.100 | 35.6% | 0.7290 | – |

Intervals that exclude zero: 2 of 15 (quantum_kernel - classical_mlp, quantum_kernel - classical_logreg).

## 3. The other experiments with every stage inside the inner splits

Encoding ablation (25 splits; reference = the classifier of the all-nested run; check of v09's model on one split: {'ablation_reference_r0k0': 0.6925675675675675, 'cv_vqc_r0k0': 0.6925675675675675, 'identical': True}).

| Encoding | Mean AUC, reported | Mean AUC, all nested | Difference from the reference | 95% CI | Corrected p | Holm (4) |
|---|---|---|---|---|---|---|
| data_reuploading | 0.7318 | 0.6869 | – | – | – | – |
| angle | 0.6451 | 0.7084 | +0.0215 | -0.143 to +0.186 | 0.7900 | 1.0000 |
| dense_angle | 0.7258 | 0.6702 | -0.0167 | -0.200 to +0.166 | 0.8522 | 1.0000 |
| amplitude | 0.6916 | 0.7031 | +0.0162 | -0.158 to +0.190 | 0.8491 | 1.0000 |
| iqp | 0.6678 | 0.7208 | +0.0339 | -0.131 to +0.199 | 0.6750 | 1.0000 |
| reuploading_frozen | 0.6972 | 0.6300 | – | – | – | – |
| projection_once | 0.6967 | 0.6968 | – | – | – | – |
| projection_once_frozen | 0.6917 | 0.6326 | – | – | – | – |

Range of the five original encodings: 0.0506, 0.35 standard deviations of the reference (reported: 0.0867, 0.98).

| Effect of the two-by-two design | Mean | 95% CI | Corrected p | Holm (3) | Mean, reported |
|---|---|---|---|---|---|
| learned_vs_frozen | +0.0605 | -0.021 to +0.142 | 0.1391 | 0.4173 | +0.0198 |
| every_layer_vs_once | -0.0063 | -0.096 to +0.084 | 0.8864 | 1.0000 | +0.0203 |
| interaction | -0.0073 | -0.176 to +0.162 | 0.9299 | 1.0000 | +0.0295 |

Control models (reference: the classifier of the all-nested run, 0.6869; reported: 0.7318).

| Control | Mean AUC, reported (v12) | Mean AUC, all nested | Difference from the reference | 95% CI | Corrected p | Holm (2) | Difference, reported |
|---|---|---|---|---|---|---|---|
| no_entangler | 0.6797 | 0.6883 | +0.0014 | -0.080 to +0.082 | 0.9719 | 1.0000 | -0.0521 |
| random_projection | 0.7020 | 0.6726 | -0.0143 | -0.159 to +0.131 | 0.8407 | 1.0000 | -0.0298 |

Without the follow-up biopsies (n_train = 126.4, n_test = 31.6).

| Model | CV AUC, reported (v12) | CV AUC, all nested | Held-out, reported | Held-out, all nested |
|---|---|---|---|---|
| Variational quantum classifier | 0.6713 | 0.6740 | 0.5774 | 0.5879 |
| Quantum kernel | 0.5950 | 0.6054 | 0.6532 | 0.5926 |
| Neural network (twin of the classifier) | 0.6985 | 0.6782 | 0.5953 | 0.6525 |
| RBF support-vector machine | 0.6898 | 0.6803 | 0.6094 | 0.5892 |
| XGBoost | 0.7194 | 0.7329 | 0.5892 | 0.6633 |
| Logistic regression | 0.6906 | 0.6948 | 0.5623 | 0.7205 |

| Pair | Mean diff., reported (v12) | Corrected p | Mean diff., all nested | 95% CI | Corrected p | Holm (6) |
|---|---|---|---|---|---|---|
| Quantum kernel − XGBoost | -0.1244 | 0.0723 | -0.1275 | -0.303 to +0.048 | 0.1470 | 0.8819 |
| Quantum kernel − RBF SVM | -0.0948 | 0.1259 | -0.0749 | -0.221 to +0.071 | 0.2994 | 1.0000 |
| VQC − Quantum kernel | +0.0763 | 0.3141 | +0.0686 | -0.103 to +0.240 | 0.4160 | 1.0000 |
| VQC − XGBoost | -0.0481 | 0.4670 | -0.0589 | -0.223 to +0.105 | 0.4664 | 1.0000 |
| VQC − MLP | -0.0272 | 0.5667 | -0.0042 | -0.116 to +0.107 | 0.9383 | 1.0000 |
| VQC − RBF SVM | -0.0185 | 0.7348 | -0.0063 | -0.149 to +0.136 | 0.9285 | 1.0000 |

Learning curve: mean AUC on the held-out set of three subsets per size, all nested (reported run in brackets).

| Model | 10% (22) | 20% (45) | 30% (67) | 50% (112) | 75% (168) | 100% (224) |
|---|---|---|---|---|---|---|
| Variational quantum classifier | 0.496 (0.525) | 0.631 (0.649) | 0.587 (0.699) | 0.731 (0.619) | 0.556 (0.681) | 0.716 (0.686) |
| Quantum kernel | – | – | 0.446 (0.706) | 0.679 (0.554) | 0.517 (0.714) | 0.675 (0.574) |
| Neural network (twin of the classifier) | 0.614 (0.548) | 0.670 (0.690) | 0.703 (0.672) | 0.687 (0.651) | 0.669 (0.746) | 0.838 (0.787) |
| RBF support-vector machine | 0.558 (0.528) | 0.569 (0.613) | 0.613 (0.657) | 0.612 (0.627) | 0.640 (0.749) | 0.798 (0.711) |
| XGBoost | 0.500 (0.500) | 0.524 (0.613) | 0.601 (0.620) | 0.607 (0.557) | 0.706 (0.731) | 0.747 (0.687) |
| Logistic regression | 0.585 (0.587) | 0.634 (0.622) | 0.648 (0.638) | 0.585 (0.603) | 0.724 (0.710) | 0.715 (0.717) |

At the smallest size the stages are fitted on 22 samples: 14501 probes without a missing value, 11 of 896 held-out values of the selected probes take the training median (means of three subsets).

Sample efficiency: 20 subsets per size, one-to-one class ratio; mean AUC on the held-out set, all nested (reported run in brackets).

| Model | 10 per class | 20 per class |
|---|---|---|
| Variational quantum classifier | 0.559 (0.582) | 0.540 (0.595) |
| Neural network (twin of the classifier) | 0.585 (0.582) | 0.572 (0.612) |
| XGBoost | 0.541 (0.564) | 0.537 (0.607) |
| RBF support-vector machine | 0.556 (0.579) | 0.583 (0.618) |
| Logistic regression | 0.537 (0.573) | 0.536 (0.607) |

Classifier minus its twin: 10 per class -0.0255, twin ahead on 13 of 20 subsets, Wilcoxon p 0.2943 (reported +0.0010, 8 of 20); 20 per class -0.0325, twin ahead on 16 of 20 subsets, Wilcoxon p 0.0172 (reported -0.0171, 13 of 20).

## 4. The kernel arm with every state prepared once

Final training run (224 training and 56 held-out samples), one thread, nothing else running; 5 measurements each, alternating; medians (range).

| Implementation | State preparations | The two matrices | The whole arm |
|---|---|---|---|
| Training states prepared for each matrix (v13) | 504 | 5.49 s (5.34 to 5.70) | 5.60 s (5.31 to 5.67) |
| Every state prepared once | 280 | 2.98 s (2.94 to 3.11) | 3.07 s (2.96 to 3.41) |

Classical twin: 0.17 s. Whole arm over the twin: 32.4 and 17.8. Reported run: 2457 s. AUC 0.5737 in both; largest difference of a held-out score from the reported run: 1.1e-14.

## 5. Gate noise, readout errors and shots

Noise of strength p: a two-qubit depolarising channel with probability p after every CNOT, a one-qubit one with p / 10 after every one-qubit gate, every measured bit flipped with probability p. Data, splits, seeds and training of the reported run. Mean AUC of the 25 splits.

Quantum kernel (without noise and with exact entries the arm is the one of the reported run: True):

| p | Mean diagonal entry | Median off-diagonal entry | exact | 10,000 shots | 1,000 shots | 100 shots |
|---|---|---|---|---|---|---|
| 0.0 | 1.0000 | 0.0367 | 0.6688 | 0.6696 | 0.6660 | 0.6533 |
| 0.001 | 0.8242 | 0.0334 | 0.6706 | 0.6639 | 0.6623 | 0.6509 |
| 0.003 | 0.5614 | 0.0282 | 0.6723 | 0.6751 | 0.6653 | 0.6489 |
| 0.01 | 0.1549 | 0.0196 | 0.6626 | 0.6600 | 0.6433 | 0.5954 |
| 0.03 | 0.0189 | 0.0158 | 0.6587 | 0.5763 | 0.5219 | 0.5143 |

Change against the arm without noise and with exact entries (95% CI, corrected p):

| p | exact | 10,000 shots | 1,000 shots | 100 shots |
|---|---|---|---|---|
| 0.0 | – | +0.0008 (-0.012 to +0.014; 0.8974) | -0.0028 (-0.033 to +0.027; 0.8494) | -0.0155 (-0.081 to +0.050; 0.6309) |
| 0.001 | +0.0018 (-0.027 to +0.030; 0.8958) | -0.0049 (-0.029 to +0.019; 0.6764) | -0.0065 (-0.046 to +0.033; 0.7402) | -0.0179 (-0.079 to +0.043; 0.5531) |
| 0.003 | +0.0035 (-0.029 to +0.036; 0.8237) | +0.0063 (-0.029 to +0.042; 0.7175) | -0.0035 (-0.046 to +0.039; 0.8684) | -0.0199 (-0.096 to +0.056; 0.5952) |
| 0.01 | -0.0062 (-0.033 to +0.020; 0.6350) | -0.0087 (-0.049 to +0.031; 0.6574) | -0.0255 (-0.095 to +0.044; 0.4565) | -0.0734 (-0.174 to +0.027; 0.1445) |
| 0.03 | -0.0100 (-0.081 to +0.061; 0.7744) | -0.0925 (-0.202 to +0.017; 0.0942) | -0.1469 (-0.291 to -0.002; 0.0465) | -0.1544 (-0.302 to -0.007; 0.0413) |

Held-out set: p = 0.0: exact 0.5737, 10,000 shots 0.5859, 1,000 shots 0.5895, 100 shots 0.6028; p = 0.001: exact 0.5717, 10,000 shots 0.5830, 1,000 shots 0.6048, 100 shots 0.5717; p = 0.003: exact 0.5879, 10,000 shots 0.5867, 1,000 shots 0.5790, 100 shots 0.5826; p = 0.01: exact 0.5818, 10,000 shots 0.5968, 1,000 shots 0.5875, 100 shots 0.5766; p = 0.03: exact 0.6000, 10,000 shots 0.5079, 1,000 shots 0.4869, 100 shots 0.4832.

Variational classifier. Trained without noise through the density-matrix simulation it reaches 0.7318 (reported run, PennyLane's state-vector circuit: 0.7318; largest difference on a split 0.0000; 25 of 25 splits equal to six decimals).

Trained without noise, run with noise:

| p | exact | 10,000 shots | 1,000 shots | 100 shots |
|---|---|---|---|---|
| 0.0 | 0.7318 | 0.7318 (+0.0000; -0.003 to +0.003; 0.9996) | 0.7315 (-0.0002; -0.006 to +0.006; 0.9357) | 0.7265 (-0.0052; -0.018 to +0.008; 0.4222) |
| 0.001 | 0.7322 (+0.0004; -0.001 to +0.002; 0.6142) | 0.7320 (+0.0002; -0.002 to +0.003; 0.8625) | 0.7312 (-0.0006; -0.007 to +0.006; 0.8569) | 0.7257 (-0.0061; -0.018 to +0.006; 0.3202) |
| 0.003 | 0.7324 (+0.0006; -0.002 to +0.003; 0.6451) | 0.7321 (+0.0003; -0.003 to +0.003; 0.8121) | 0.7309 (-0.0009; -0.007 to +0.005; 0.7701) | 0.7267 (-0.0050; -0.019 to +0.009; 0.4536) |
| 0.01 | 0.7313 (-0.0005; -0.006 to +0.005; 0.8531) | 0.7314 (-0.0004; -0.006 to +0.006; 0.8967) | 0.7297 (-0.0020; -0.011 to +0.007; 0.6486) | 0.7180 (-0.0137; -0.034 to +0.006; 0.1697) |
| 0.03 | 0.7298 (-0.0020; -0.014 to +0.010; 0.7349) | 0.7291 (-0.0026; -0.015 to +0.010; 0.6622) | 0.7210 (-0.0108; -0.028 to +0.006; 0.2069) | 0.6903 (-0.0415; -0.068 to -0.015; 0.0040) |

Trained and run with noise:

| p | exact | 10,000 shots | 1,000 shots | 100 shots |
|---|---|---|---|---|
| 0.001 | 0.7333 (+0.0015; -0.007 to +0.010; 0.6964) | 0.7336 (+0.0019; -0.006 to +0.010; 0.6257) | 0.7329 (+0.0011; -0.008 to +0.010; 0.8057) | 0.7300 (-0.0018; -0.015 to +0.012; 0.7923) |
| 0.003 | 0.7301 (-0.0017; -0.032 to +0.028; 0.9099) | 0.7302 (-0.0016; -0.032 to +0.029; 0.9152) | 0.7298 (-0.0020; -0.031 to +0.027; 0.8871) | 0.7229 (-0.0088; -0.041 to +0.023; 0.5762) |
| 0.01 | 0.7378 (+0.0060; -0.039 to +0.051; 0.7864) | 0.7378 (+0.0060; -0.040 to +0.052; 0.7886) | 0.7367 (+0.0049; -0.041 to +0.050; 0.8260) | 0.7263 (-0.0055; -0.053 to +0.042; 0.8143) |
| 0.03 | 0.7280 (-0.0038; -0.086 to +0.079; 0.9258) | 0.7271 (-0.0046; -0.086 to +0.077; 0.9079) | 0.7246 (-0.0072; -0.086 to +0.072; 0.8537) | 0.6976 (-0.0342; -0.105 to +0.037; 0.3288) |

In brackets: change against the classifier trained and run without noise, 95% CI, corrected p.

Held-out set, mean of five seeds (reported 0.6832): trained without noise p = 0.0: 0.6832; p = 0.001: 0.6832; p = 0.003: 0.6840; p = 0.01: 0.6840; p = 0.03: 0.6881. Trained with noise p = 0.001: 0.6812; p = 0.003: 0.6804; p = 0.01: 0.6889; p = 0.03: 0.6804.

