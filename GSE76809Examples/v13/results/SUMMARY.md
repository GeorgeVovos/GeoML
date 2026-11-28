# v13 — answers to the review of November 2026: results

Every number is in `v13_results.json`. The reported run (v11) is unchanged. v13 was designed after the results of v11 and v12 were known; it is an additional analysis and replaces no reported number.

## 1. Stages 8 to 11 inside the inner splits

Twenty-five splits of v11; corrected repeated-CV t-test with n_train = 179.2 and n_test = 44.8; Holm over six.

Checks: the search of v11, run through the code of v13, returns the settings and the scores of the reported run in 25 of 25 splits (XGBoost), 25 of 25 splits (RBF SVM), 25 of 25 splits (L1 logistic regression), 25 of 25 splits (Quantum kernel); the twin network of v11 through the neural path of v13 returns the stored scores in 25 of 25; where the nested search chooses the setting of the reported run the AUC is that of the reported run: True.

| Model | CV AUC, reported (v11) | CV AUC, nested | Mean change (range) | 95% CI of the change | Splits higher / lower / equal |
|---|---|---|---|---|---|
| Variational quantum classifier | 0.7318 ± 0.0882 | 0.7096 ± 0.1338 | -0.0222 (-0.302 to +0.208) | -0.167 to +0.123 | 10 / 15 / 0 |
| Quantum kernel | 0.6688 ± 0.1312 | 0.6763 ± 0.1107 | +0.0075 (-0.127 to +0.132) | -0.057 to +0.072 | 13 / 7 / 5 |
| Neural network (twin of the classifier) | 0.7184 ± 0.1129 | 0.7195 ± 0.1159 | +0.0011 (-0.275 to +0.264) | -0.142 to +0.144 | 10 / 15 / 0 |
| RBF support-vector machine | 0.7484 ± 0.0895 | 0.7591 ± 0.1006 | +0.0108 (-0.118 to +0.111) | -0.054 to +0.075 | 12 / 9 / 4 |
| XGBoost | 0.7431 ± 0.0930 | 0.7400 ± 0.0814 | -0.0030 (-0.096 to +0.181) | -0.060 to +0.054 | 9 / 13 / 3 |
| Logistic regression | 0.6745 ± 0.0891 | 0.6622 ± 0.1075 | -0.0123 (-0.142 to +0.064) | -0.058 to +0.034 | 6 / 10 / 9 |

CV AUC: mean ± SD of the 25 per-split values.

The six comparisons:

| Pair | Mean diff., reported | Corrected p | Holm (6) | Mean diff., nested | 95% CI | Corrected p | Holm (6) | Critical diff. | MDE 80% |
|---|---|---|---|---|---|---|---|---|---|
| Quantum kernel − XGBoost | -0.0743 | 0.3117 | 1.0000 | -0.0638 | -0.197 to +0.069 | 0.3333 | 1.0000 | 0.133 | 0.189 |
| Quantum kernel − RBF SVM | -0.0796 | 0.2425 | 1.0000 | -0.0829 | -0.223 to +0.057 | 0.2340 | 1.0000 | 0.140 | 0.198 |
| VQC − Quantum kernel | +0.0630 | 0.3657 | 1.0000 | +0.0333 | -0.153 to +0.220 | 0.7157 | 1.0000 | 0.186 | 0.264 |
| VQC − XGBoost | -0.0113 | 0.8102 | 1.0000 | -0.0304 | -0.175 to +0.115 | 0.6685 | 1.0000 | 0.145 | 0.205 |
| VQC − MLP | +0.0134 | 0.7635 | 1.0000 | -0.0099 | -0.083 to +0.063 | 0.7815 | 1.0000 | 0.073 | 0.103 |
| VQC − RBF SVM | -0.0166 | 0.7157 | 1.0000 | -0.0496 | -0.197 to +0.097 | 0.4934 | 1.0000 | 0.147 | 0.208 |

Comparisons below 0.05 after Holm: reported 0, nested 0. Smallest p of the corrected test, before Holm: reported 0.2425, nested 0.2340. The uncorrected paired t-test, which counts the 25 overlapping splits as independent, puts 3 of the six below 0.05 in the reported run (smallest p 0.0036) and 2 in the nested run (smallest p 0.0031).

What the inner validation saw. Inner AUC of the chosen setting, mean over the 25 splits (range):

| Model | Inner AUC, search of v11 | Inner AUC, nested search | Difference | Splits where v11's is higher | Outer AUC (v11) | Splits with the same setting |
|---|---|---|---|---|---|---|
| XGBoost | 0.8175 (0.742 to 0.905) | 0.7200 (0.610 to 0.829) | +0.0975 | 24 of 25 | 0.7431 | 2 of 25 |
| RBF support-vector machine | 0.8364 (0.765 to 0.928) | 0.7322 (0.646 to 0.825) | +0.1041 | 25 of 25 | 0.7484 | 3 of 25 |
| Logistic regression | 0.7871 (0.707 to 0.870) | 0.6621 (0.557 to 0.735) | +0.1249 | 25 of 25 | 0.6745 | 9 of 25 |
| Quantum kernel | 0.7082 (0.505 to 0.832) | 0.6326 (0.532 to 0.771) | +0.0756 | 21 of 25 | 0.6688 | 5 of 25 |

AUC on the early-stopping part at the chosen epoch, mean over the 25 splits (range):

| Model | Reported (v11) | Nested | Difference | Splits where v11's is higher | Mean chosen epoch, v11 / nested |
|---|---|---|---|---|---|
| Variational quantum classifier | 0.8328 (0.591 to 0.961) | 0.7482 (0.506 to 0.931) | +0.0846 | 20 of 25 | 12.8 / 12.1 |
| Neural network (twin of the classifier) | 0.8524 (0.601 to 1.000) | 0.7388 (0.483 to 0.944) | +0.1136 | 21 of 25 | 14.4 / 23.2 |

Of the 16 probes chosen on the whole training part of a split, 8.6 on average (3 to 12) are also chosen on the fitting part of its inner split alone.

Held-out set (56 samples; the two neural models are the mean of five seeds):

| Model | AUC, reported (v11) | AUC, nested | Setting, reported | Setting, nested |
|---|---|---|---|---|
| Variational quantum classifier | 0.6832 ± 0.0310 | 0.6525 ± 0.0428 | – | – |
| Quantum kernel | 0.5737 | 0.5879 | {'C': 100.0} | {'C': 1.0} |
| Neural network (twin of the classifier) | 0.7552 ± 0.0698 | 0.6574 ± 0.0652 | – | – |
| RBF support-vector machine | 0.7111 | 0.6929 | {'C': 100.0, 'gamma': 0.1} | {'C': 1.0, 'gamma': 1.0} |
| XGBoost | 0.6869 | 0.7071 | {'learning_rate': 0.2, 'max_depth': 4, 'min_child_weight': 1, 'n_estimators': 50} | {'learning_rate': 0.1, 'max_depth': 3, 'min_child_weight': 1, 'n_estimators': 150} |
| Logistic regression | 0.7172 | 0.7333 | {'C': 0.1} | {'C': 1.0} |

## 2. Intervals of the held-out AUC, by sample and by patient

Held-out set: 56 samples (45 cases, 11 controls) of 25 patients (18 with cases, 7 controls). Percentile bootstrap, 2000 resamples, seed 2026, within class; scores of the reported run (first of the five seeds for the two neural models).

| Model | AUC | 95% interval, samples resampled (v11) | Width | 95% interval, patients resampled | Width | AUC × 495 | Tied pairs |
|---|---|---|---|---|---|---|---|
| Variational quantum classifier | 0.6424 | 0.4222 to 0.8485 | 0.426 | 0.3594 to 0.9205 | 0.561 | 318.0 | 0 |
| Quantum kernel | 0.5737 | 0.3899 to 0.7414 | 0.352 | 0.3860 to 0.7892 | 0.403 | 284.0 | 0 |
| Neural network (twin of the classifier) | 0.6737 | 0.4626 to 0.8717 | 0.409 | 0.4305 to 0.8980 | 0.467 | 333.5 | 25 |
| RBF support-vector machine | 0.7111 | 0.5333 to 0.8687 | 0.335 | 0.5167 to 0.8995 | 0.383 | 352.0 | 0 |
| XGBoost | 0.6869 | 0.4444 to 0.8930 | 0.449 | 0.4153 to 0.9158 | 0.500 | 340.0 | 0 |
| Logistic regression | 0.7172 | 0.5333 to 0.8828 | 0.349 | 0.4984 to 0.9359 | 0.438 | 355.0 | 0 |

The AUC is a count of case–control pairs out of 45 × 11 = 495; a tied pair counts one half, so the AUC moves in steps of 0.0010 where scores tie and 0.0020 otherwise.

## 3. Cost of the two quantum models with another implementation

Quantum kernel, final training run (224 training and 56 held-out samples, 37744 kernel entries), one thread, nothing else running:

| Quantity | Value |
|---|---|
| Reported run: one circuit per entry, during the parallel run | 2457 s (65.1 ms per entry) |
| The same circuit on the idle machine, 300 entries timed | 23.5 ms per entry, 887 s for all entries |
| State vectors and their overlaps, the two matrices: 504 state preparations for the 280 samples | 5.18 s |
| The whole arm on state vectors (matrices, tuning of C, fit, scores) | 5.29 s |
| Classical twin (RBF support-vector machine, tuned) | 0.18 s |
| Largest difference of an entry from the circuit's | 8.9e-16 |
| Largest difference of a held-out score from the reported run's | 1.1e-14 |
| AUC and C, state vectors / reported run | 0.5737, 100.0 / 0.5737, 100.0 |

Reported time over the whole arm on state vectors: 464. Whole arm on state vectors over the classical twin: 29.9. The training states are prepared twice, once for each matrix (224 + 56 + 224 preparations); keeping them would need 280 and was not timed.

Variational classifier, one epoch on the 292 rows of the final training run after oversampling, batches of 24, one thread, nothing else running (2 epochs timed):

| Quantity | Value |
|---|---|
| One circuit execution per sample (the reported implementation) | 9.63 s per epoch (33.0 ms per row) |
| One circuit execution per batch | 0.47 s per epoch (1.62 ms per row) |
| Classical twin | 9.8 ms per epoch |
| Largest difference of an output between the two circuits, before / after the epochs | 6.0e-08 / 1.2e-07 |
| Largest difference of a parameter after the epochs | 8.9e-08 |

Per sample over per batch: 20.4. Per batch over the classical twin: 48. Per sample over the classical twin: 986. Reported run, whole training: 1441 s against 1.67 s, ratio 861.

## 4. What the readout measures

The classifier measures Z, X and Y on each of the four qubits after the last entangling ring. On the state before that ring, each of these 12 measurements is the expectation of one Pauli string (leftmost letter: qubit 0):

| Measured after the ring | String before the ring | Sign | Qubits it acts on |
|---|---|---|---|
| Z on qubit 0 | IZZZ | + | 3 |
| Z on qubit 1 | ZZII | + | 2 |
| Z on qubit 2 | ZZZI | + | 3 |
| Z on qubit 3 | ZZZZ | + | 4 |
| X on qubit 0 | XXII | + | 2 |
| X on qubit 1 | IXXI | + | 2 |
| X on qubit 2 | IIXX | + | 2 |
| X on qubit 3 | XXIX | + | 3 |
| Y on qubit 0 | XYZZ | + | 4 |
| Y on qubit 1 | ZYXI | + | 3 |
| Y on qubit 2 | ZZYX | + | 4 |
| Y on qubit 3 | YYZY | − | 4 |

Strings on 2 qubits: 4, 3 qubits: 4, 4 qubits: 4. Checked on the circuit of v06 with 20 random inputs and weights: largest difference 4.4e-16.

## 5. Check of the stages

Stages 8 to 11 as written in v13 (`nested.FoldStages`), fitted on the training part of each of the 26 splits, against the features of v11: largest difference 0.0e+00.

