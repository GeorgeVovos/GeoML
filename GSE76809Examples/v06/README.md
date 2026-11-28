# GSE76809 v06 — Fair Quantum vs Classical Comparison

> **Status (28 November 2026).** This is the reference pipeline of the
> "original protocol". The dissertation quotes its seeded run for comparison
> only and reports [v11](../v11/README.md), which corrects defects of this
> version that were found later: 14 healthy controls missed by the label
> rules, splits per sample, early stopping on the scored data, a checkpoint
> restore that restored nothing, and the scaling and tuning of the quantum
> kernel (the table in the v11 README). The sections "Actual Results" and
> "What This Means" describe the earlier, unseeded run; where the seeded run
> in `results/` differs, a note says so. The [main README](../../README.md)
> describes every version.

## Purpose

v06 addresses the methodological flaws of v04 (SMOTE leakage) and v05 (undertuned baselines) to provide a **scientifically rigorous** comparison between quantum and classical machine learning on gene expression data.

## What's New in v06

| Fix | v04/v05 Problem | v06 Solution |
|-----|-----------------|--------------|
| **Per-fold SMOTE** | v04 applied SMOTE before CV splits → data leakage | SMOTE applied inside each fold; validation never sees synthetic data |
| **Parameter-matched MLP** | v04: 120K params; v05: 26K params — both unfair comparisons | MLP has ~1,600 params, same as VQC (~1,500 params) |
| **Data reuploading VQC** | Single amplitude encoding limits expressiveness | Re-encodes input at every layer — provably more expressive |
| **Classical RBF SVM** | No direct kernel comparison existed | RBF SVM on same PCA data as quantum kernel |
| **Tuned XGBoost** | Fixed hyperparams → catastrophic failure at small data | Inner CV selects optimal depth/trees/learning rate per fold |
| **Fine-grained learning curves** | Only tested 25/50/75/100% | Tests 10/20/30/50/75/100% with 3 repeats each |
| **McNemar's test** | Only paired t-tests (weak with 5 folds) | Per-sample agreement test on holdout predictions |
| **Cohen's d** | No effect sizes reported | Quantifies practical significance alongside p-values |

## Models

### Quantum Models

#### 1. Data Reuploading VQC (~1,500 parameters)

**Key innovation**: Instead of encoding data once (amplitude encoding), re-encodes the input features at **every layer** with learned projections. This is based on Pérez-Salinas et al. (2020) and provides universal function approximation with just 4 qubits.

```
For each of 8 layers:
  For each qubit q:
    RY(Σ w[l,q,i] * x[i])   ← learned linear combination of ALL 16 features
    RZ(θ[l,q])               ← variational (data-independent)
    RX(φ[l,q])               ← variational
  CNOT ring entanglement

Measurement: ⟨Z⟩, ⟨X⟩, ⟨Y⟩ on each qubit → 12 quantum features
Post-net: 12 → 64 → 1
```

**Why this is better**: Each layer creates a *different* embedding of the data into Hilbert space. The circuit can express functions that require exponentially many terms in a Fourier series, while using only O(qubits × layers) parameters.

#### 2. Quantum Kernel SVM (0 trained parameters in feature map)

**Improvement**: All-to-all ZZ connectivity (v04/v05 used ring-only), depth=3.

```
Feature map U(x) applied 3 times:
  Hadamard layer → RZ(x_i) per qubit → ALL-PAIRS ZZ(x_i·x_j) interaction

Kernel: k(x1, x2) = |⟨0|U†(x2)·U(x1)|0⟩|²
```

The all-to-all connectivity means **every pair of genes** has its interaction encoded, not just adjacent ones. With 6 PCA components, this captures all 15 pairwise interactions per depth repetition.

### Classical Models

#### 3. Parameter-Matched MLP (~1,600 parameters)

Architecture: `16 → 48 → 16 → 1` with GELU + Dropout(0.2).

**Deliberately matched** to VQC parameter count. Uses identical:
- Optimizer (Adam, lr=0.005)
- Training epochs (80)
- Early stopping (patience=15)
- Per-fold SMOTE
- Loss: plain binary cross-entropy (the class weights were removed; see *Methodology fixes*)

If VQC outperforms this, the quantum circuit's **structure** (entanglement, interference) is providing benefit beyond what parameters alone give.

#### 4. Classical RBF SVM

RBF kernel: `k(x,y) = exp(-γ||x-y||²)` on same 6-dim PCA data as quantum kernel.

**Direct comparison**: Both SVMs see the same data representation. The only difference is the kernel function. If quantum kernel beats RBF, the quantum Hilbert space captures structure that Gaussian similarity misses.

#### 5. Tuned XGBoost

Grid-searched over `{max_depth: [2,3,4], n_estimators: [50,100,150], learning_rate: [0.05,0.1,0.2], min_child_weight: [1,3,5]}` via inner 3-fold CV.

Uses `scale_pos_weight` for class imbalance. This gives XGBoost its best chance — no more arbitrary fixed hyperparameters.

#### 6. L1 logistic regression (added later)

`model_classical_logreg.py` wraps `shared/model_classical_logreg.py`: an L1-regularised logistic regression on the 16 selected features, with `C` chosen from `{0.01, 0.1, 1, 10}` by inner CV. It is a simple linear baseline. It is in the seeded run in `results/`, and not in the tables of the earlier run below.

## Evaluation Methodology

### Per-Fold SMOTE (Correct Approach)

```python
for train_idx, val_idx in kfold.split(X, y):
    X_fold_train, y_fold_train = smote.fit_resample(X[train_idx], y[train_idx])
    X_fold_val = X[val_idx]  # NEVER augmented — pure real samples
```

This ensures validation performance reflects generalization to real unseen data.

### Learning Curves (Small-Data Regime)

Tests at **10%, 20%, 30%, 50%, 75%, 100%** with 3 random subsets per fraction.

The quantum advantage hypothesis: quantum models should maintain AUC at small data sizes where classical tree methods collapse (due to the exponential Hilbert space providing implicit regularization).

### Statistical Tests

| Test | What it measures | Advantage over t-test |
|------|-----------------|----------------------|
| **Paired t-test** | Mean AUC difference across 5 folds | Standard approach |
| **Cohen's d** | Practical significance (effect size) | Not inflated by n |
| **McNemar's test** | Per-sample prediction agreement | Uses all 54 test samples, not just 5 fold means |
| **Corrected resampled t-test** (added later) | The same difference, with the variance corrected for the overlap of the training sets | Does not count the 5 folds as independent |
| **Wilcoxon signed-rank** (added later) | Paired difference without a normality assumption | Cannot go below p = 0.0625 with 5 folds |
| **Holm correction** (added later) | Family-wise error over the comparisons | Controls multiplicity |

## Running

```bash
cd v06
python compare_models.py
```

Results saved to `v06/results/v06_comparison_results.json`.

## Expected Runtime

- VQC (data reuploading): ~3-5 min/fold on CPU (faster than v04's amplitude encoding)
- Quantum Kernel: ~3-5 min/fold (all-to-all ZZ is O(n²) but on 6 qubits)
- Classical models: < 10 seconds total
- Learning curves: ~30-60 min (many VQC evaluations at reduced epochs)
- **Initial estimate: 2-4 hours on CPU**
- **Actual measured runtime (May 2026): ~366 minutes (~6.1 h)** — dominated by the
  quantum kernel (1501 s on holdout + 18 LC quantum kernels) and the VQC
  (877 s on holdout + 5 CV folds + 18 LC repeats).

---

## Actual Results (from `results/v06_comparison_results.json`)

> **Updated 17 November 2026.** The numbers in this section are those of the
> earlier, unseeded run, whose file is now `results/old/v06_comparison_results.json`.
> `results/` holds the seeded run of 17 November 2026, which the dissertation
> quotes as "the original protocol" (cross-validation mean AUC: XGBoost
> 0.8921, logistic regression 0.8322, SVM 0.8121, VQC 0.8027, MLP 0.7979,
> quantum kernel 0.5700). The note under *What This Means* lists what else
> changes in the seeded run.
> See [results/README.md](results/README.md).

Results below are from the corrected pipeline (per-fold SMOTE, per-fold and
per-subsample feature engineering, holdout VQC/MLP with `use_smote=False`,
exact-binomial McNemar for small disagreement counts). Total runtime:
**366.4 minutes**.

### Holdout (54 test samples)

| Model              | Accuracy | AUC      | F1(SSc) | Time (s) |
|---                 |---       |---       |---      |---       |
| **Classical XGB**  | 0.889    | **0.948**| 0.936   | 1.3      |
| Quantum VQC        | **0.926**| 0.905    | **0.957**| 877.1   |
| Classical MLP      | 0.907    | 0.902    | 0.947   | 0.7      |
| Classical RBF SVM  | 0.833    | 0.872    | 0.894   | 15.3     |
| Quantum Kernel     | 0.833    | 0.707    | 0.907   | 1501.0   |

Headline: **tuned XGBoost wins AUC**, but **VQC wins Accuracy and F1**, and the
parameter-matched MLP is essentially tied with VQC on AUC (0.902 vs 0.905).

### 5-Fold Cross-Validation AUC

| Model              | Mean AUC  | Std   | Min   | Max   |
|---                 |---        |---    |---    |---    |
| **Classical XGB**  | **0.899** | 0.101 | 0.745 | 0.991 |
| Quantum VQC        | 0.822     | 0.069 | 0.728 | 0.917 |
| Classical RBF SVM  | 0.812     | 0.112 | 0.634 | 0.932 |
| Classical MLP      | 0.776     | 0.093 | 0.648 | 0.926 |
| Quantum Kernel     | 0.570     | 0.129 | 0.446 | 0.801 |

On CV, the VQC has the **lowest variance** (std = 0.069) of any model — the
parameter-matched MLP swings much more (0.093) and XGBoost more again (0.101).
VQC beats the parameter-matched MLP and the RBF-SVM on the 5-fold mean.

### Learning Curves (mean AUC across 3 repeats per fraction; per-subsample refit)

| Model             | 10%    | 20%    | 30%    | 50%    | 75%    | 100%   |
|---                |---     |---     |---     |---     |---     |---     |
| Quantum VQC       | 0.683  | 0.729  | 0.779  | 0.880  | 0.874  | 0.883  |
| Classical MLP     | 0.671  | 0.785  | 0.774  | 0.847  | 0.923  | 0.919  |
| Classical XGB     | 0.500  | 0.712  | 0.701  | 0.756  | 0.915  | 0.946  |
| Classical RBF SVM | 0.310  | 0.557  | 0.548  | 0.593  | 0.820  | 0.872  |
| Quantum Kernel    | N/A    | N/A    | 0.649  | 0.623  | 0.732  | 0.707  |

Quantum kernel runs only at `frac ≥ 0.30` (smaller subsets cause its inner
3-fold C-tuning to produce undefined ROC AUC).

**Small-data observation**: At 10 % of training data (~21 samples) the VQC
holds AUC 0.683 while XGBoost collapses to 0.500 (no signal) and the RBF SVM
collapses to 0.310 (worse than random). Even the parameter-matched MLP starts
below VQC at 10 % and only overtakes it at 75 %. This is consistent with the
"quantum models degrade gracefully in low-data" hypothesis.

> **Note (18 November 2026).** The SVM values below 0.5 on the learning
> curve (0.310 at 10 %, and one repetition each at 20–50 %) are an artefact
> of `predict_proba`: the Platt calibration, fitted by an internal 5-fold CV
> on 21 samples with 2–3 controls, inverts the scores. Scored by
> `decision_function`, the same models give 0.690, 0.731, 0.691 and 0.744 at
> 10–50 %. The cross-validation and holdout values are not affected (both
> scores give the same AUC there). These SVM values are identical in the
> earlier and the seeded run.

### Statistical Tests (paired t-test on 5 CV fold AUCs)

| Comparison              | t      | p       | Cohen's d | Significant?          |
|---                      |---     |---      |---        |---                    |
| **VQC vs Matched-MLP**  |  1.090 | 0.3368  |  0.505    | No (medium effect)    |
| VQC vs Tuned-XGB        | -1.468 | 0.2161  | -0.795    | No (medium effect)    |
| VQC vs RBF-SVM          |  0.173 | 0.8710  |  0.097    | No (negligible)       |
| **Q-Kernel vs RBF-SVM** | -4.688 | **0.0094** | -1.791 | **Yes** (SVM wins)    |
| **Q-Kernel vs XGB**     | -6.697 | **0.0026** | -2.538 | **Yes** (XGB wins)    |
| **VQC vs Q-Kernel**     |  3.185 | **0.0334** |  2.178 | **Yes** (VQC wins)    |

### McNemar's Tests (per-sample agreement on holdout)

| Comparison           | p      | Significant?  |
|---                   |---     |---            |
| VQC vs Matched-MLP   | 1.000  | No            |
| VQC vs Tuned-XGB     | 0.625  | No            |
| Q-Kernel vs RBF-SVM  | 1.000  | No            |

McNemar uses an exact binomial test when `b+c < 25` (the case here, n=54
holdout). Within the holdout, none of the top three (VQC, MLP, XGB) make
significantly different predictions — they disagree on at most a handful of
samples and the disagreements are evenly split.

---

## Methodology fixes (May 2026)

The v06 code already targeted the v04 SMOTE-leakage problem at the design
level, but the implementation still had several issues that were corrected:

- **SMOTE leakage in CV (inherited from v04 pattern)** — earlier helpers
  applied SMOTE before splitting. Now `apply_smote_to_fold()` is called
  *inside each fold* so the validation rows are always pure real samples.
- **Feature-engineering leakage in CV** — ANOVA F-test, `StandardScaler`,
  PCA, and the `[0, π]` `MinMaxScaler` were fit on the full training set and
  reused per fold. Now refit per fold via `build_fold_features()`.
- **Feature-engineering leakage in learning curves** — same problem at each
  data fraction. Now refit per subsample.
- **Holdout VQC/MLP previously trained with SMOTE despite the README claim
  of holdout = real-only.** Holdout now passes `use_smote=False`; CV and LC
  still use per-fold SMOTE for VQC/MLP (XGB/SVM/QKernel never get SMOTE).
- **SMOTE + `pos_weight` contradiction** removed from VQC/MLP: SMOTE
  rebalances classes, so `BCELoss(weight=pos_weight)` was double-counting.
  Loss is now plain `nn.BCELoss()`.
- **Silent learning-curve `try/except` removed** — failures used to be
  swallowed and reported as NaN. They now propagate so they can be diagnosed.
- **Quantum-kernel `predict_proba` on a precomputed kernel fixed** —
  sklearn's `SVC(probability=True)` ignores a precomputed Gram for Platt
  scaling. Switched to `decision_function(K_val)` for AUC.
- **McNemar exact binomial for small `b+c`** — `scipy.stats.binomtest` is
  used when `b+c < 25`, χ² otherwise. Avoids invalid χ² approximations on
  the 54-sample holdout.
- **JSON encoder** — `NumpyEncoder` now also handles `np.bool_`, which broke
  the very last save step of the May 2026 run (results file rebuilt manually
  from the console log for that run; future runs save normally).

These fixes did not change the headline ranking but tightened the CV/LC AUC
distributions and made the holdout VQC/MLP comparison genuinely apples-to-apples.

---

## v04 vs v05 vs v06 Side-by-Side (post-fix, CV mean AUC ± std)

> The v06 column is the earlier, unseeded run (`results/old/`). In the seeded
> run of 17 November 2026 the v06 values are VQC 0.803, quantum kernel 0.570,
> MLP 0.798, XGBoost 0.892 and RBF SVM 0.812 (ranking XGB > SVM > VQC > MLP > Kernel).

| Model             | v04 (64 MI feats, 6-qubit, SMOTE) | v05 (16 ANOVA, 4-qubit, no SMOTE) | v06 (16 ANOVA, 4-qubit, per-fold SMOTE) |
|---                |---                                |---                                |---                                       |
| Quantum VQC       | **0.983** ± 0.014                 | 0.832 ± 0.081                     | 0.822 ± 0.069                            |
| Quantum Kernel    | 0.891 ± 0.088                     | 0.693 ± 0.111                     | 0.570 ± 0.129                            |
| Classical MLP     | 0.975 ± 0.028                     | **0.891** ± 0.067                 | 0.776 ± 0.093                            |
| Classical XGB     | 0.920 ± 0.024                     | 0.825 ± 0.067                     | **0.899** ± 0.101                        |
| Classical RBF SVM | —                                 | —                                 | 0.812 ± 0.112                            |

Within-version best:
- **v04 (post-fix)**: VQC ≈ MLP > XGB > Kernel
- **v05 (post-fix)**: MLP > VQC ≈ XGB > Kernel
- **v06 (post-fix)**: XGB > VQC > SVM ≈ MLP > Kernel

### What This Means

> **Note (28 November 2026): what the seeded run in `results/` changes.**
> The bullets below are those of the earlier run. In the seeded run:
>
> - the VQC (0.803) is above the MLP (0.798) and below the RBF SVM (0.812); its
>   spread over the folds is still the smallest;
> - at 10 % of the training data the L1 logistic regression (0.751) is above
>   the VQC (0.690), and the MLP is ahead of the VQC from 20 % on, except at
>   30 %. The SVM's 0.310 is the calibration artefact of the note of 18
>   November, and v08 found no small-data advantage, so "VQC wins decisively
>   at small data" does not hold;
> - by the corrected resampled t-test the quantum kernel is below the RBF SVM,
>   XGBoost and the logistic regression at p = 0.035, 0.031 and 0.038. After
>   the Holm correction, which the file applies to the uncorrected p-values of
>   its eight comparisons, none is significant (smallest adjusted p = 0.065);
> - McNemar's p-values are 0.453, 0.344 and 1.000; the VQC takes 1,071 s on the
>   holdout against 1.4 s for the MLP (about 770 times), and the two stage
>   runs took 629 minutes together.

- **VQC has the lowest CV variance** of any model in v06 (std 0.069), beating
  both the parameter-matched MLP (0.093) and tuned XGBoost (0.101). The
  paired t-test against the MLP is not significant (p = 0.34, Cohen's
  d = 0.51 medium effect) — so the **structural** advantage of the data-
  reuploading circuit at matched parameter count is suggestive but not
  conclusive in this dataset.
- **VQC wins decisively at small data**: at 10 % training data (~21 samples)
  VQC's mean AUC is 0.683 while RBF-SVM is 0.310 and XGBoost is 0.500
  (random). The MLP only catches up at 75 %.
- **Quantum kernel loses convincingly to RBF (p = 0.0094, d = -1.79) and to
  XGBoost (p = 0.0026, d = -2.54).** On 16 ANOVA-selected features, the
  all-to-all ZZ feature map does not capture useful structure — likely the
  high condition number of the Gram matrix on this small/feature-light
  regime.
- **Compute cost stays prohibitive**: VQC training is ~1250× slower than the
  matched MLP on holdout (877 s vs 0.7 s); the quantum kernel is the
  slowest model at 1501 s on holdout and dominates the 366-minute total.

## Theoretical Justification

> **Note (28 November 2026).** This section is the motivation written before
> the experiments, not a result. The numbers of frequency components in the
> second paragraph are not derived anywhere, and the dissertation reads the
> classifier the other way: 95.7 % of its parameters are classical, and
> neither the encoding nor the entangling gates has a detectable effect
> (Sections 5.3.4, 6.5.3 and 7.1.2).

### Why Data Reuploading?

Classical neural networks achieve universality through depth and width. Quantum circuits achieve universality through **data reuploading** — by encoding data multiple times with different projections, the circuit generates a Fourier series in the input features with exponentially many terms (due to tensor product structure of qubits).

A 4-qubit, 8-layer reuploading circuit can express functions with up to 2⁴ × 8 = 128 frequency components, while a classical network with 1,500 parameters is limited to the rank of its weight matrices (~48 effective frequencies for our architecture).

### Why Quantum Kernels for Gene Expression?

ZZ gates encode `exp(i · x_i · x_j)` — the PRODUCT of two features mapped into a quantum phase. In genomics, gene-gene interactions (epistasis) are multiplicative: gene A's effect depends on gene B's expression level. The quantum feature map naturally encodes this multiplicative structure in its very fabric.

A classical RBF kernel computes `exp(-γ||x-y||²)`. Its exponent has no cross-terms, but its feature space contains products of features of every order, so it does represent pairwise interactions; the ZZ gates put them into the feature map explicitly. Whether that helps is an empirical question, and here it did not: the quantum kernel scored below the RBF SVM in the cross-validation of every run from v06 to v14.

## File Structure

```
v06/
├── preprocess_gse76809.py  — ANOVA features, per-fold SMOTE utility
├── model_quantum_vqc.py    — Data reuploading VQC (4 qubits, 8 layers)
├── model_quantum_kernel.py — All-to-all ZZ kernel (6 qubits, depth=3)
├── model_classical_mlp.py  — Parameter-matched MLP (~1,600 params)
├── model_classical_svm.py  — Classical RBF SVM (GridSearchCV)
├── model_classical_xgb.py  — Tuned XGBoost (GridSearchCV)
├── model_classical_logreg.py — L1 logistic regression (wrapper around shared/)
├── compare_models.py       — Full pipeline: CV + holdout + learning curves + stats
├── README.md               — This file
└── results/                — Output JSON with all metrics
```
