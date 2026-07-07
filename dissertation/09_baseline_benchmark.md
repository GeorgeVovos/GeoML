# Chapter 9 — Baseline Benchmark: Quantum vs Classical (v06)

*(Target: ~14 pages)*

## 9.1 The v06 reference design
- The culmination of an iterative development process that progressively removed
  sources of unfair advantage (early leakage, unmatched capacity, under-tuned
  baselines).
- Design pillars: per-fold SMOTE, per-fold feature engineering, parameter-matched
  VQC/MLP, tuned XGBoost/SVM via inner GridSearchCV, and Nadeau–Bengio
  statistical testing.

## 9.2 Why v06 is the fair-comparison reference
- Every preprocessing step refits inside each CV fold (no leakage).
- VQC and MLP matched to ~1,500 trainable parameters.
- Classical baselines tuned as hard as the quantum model.

## 9.3 Headline results (5-fold CV)
| Model | AUC | Accuracy | F1 |
|-------|-----|----------|-----|
| XGBoost (tuned) | **0.899** | 0.88 | 0.91 |
| VQC (data-reuploading) | 0.822 | 0.89 | 0.92 |
| MLP (parameter-matched) | 0.821 | 0.89 | 0.92 |
| SVM (RBF) | 0.801 | 0.83 | 0.88 |
- Source: `v06/results/`.

## 9.4 Learning curves
- Performance at 10 / 20 / 30 / 50 / 75 / 100% of training data.
- Discussion of apparent VQC stability at low training fractions.

## 9.5 Statistical verdict
- Corrected tests + Cohen's d + Holm–Bonferroni.
- Conclusion: VQC is competitive but not superior; **no robust quantum advantage**.

## 9.6 Discussion
- VQC ≈ MLP suggests the "quantum" model behaves like a constrained neural net.
- Sets up the encoding-ablation question of Chapter 10.
