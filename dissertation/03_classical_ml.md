# Chapter 3 — Classical Machine Learning for Gene Expression

*(Target: ~9 pages)*

## 3.1 The small-n, large-p regime
- The curse of dimensionality; overfitting risk when p >> n.
- Bias–variance trade-off in high-dimensional biology.

## 3.2 Feature selection and dimensionality reduction
- Variance filtering (top-50% most-variable genes).
- Univariate selection: ANOVA F-test (`f_classif`).
- PCA for kernel/quantum inputs; interpretability trade-offs.

## 3.3 Class imbalance
- The ~6:1 SSc:Healthy imbalance and its effect on metrics.
- SMOTE / BorderlineSMOTE; `class_weight="balanced"` alternatives.
- Why balancing must occur inside the CV fold (leakage preview).

## 3.4 Baseline models
- **L1 logistic regression:** sparse, interpretable, the canonical omics baseline.
- **RBF-SVM:** non-linear margins on PCA features.
- **MLP:** parameter-matched neural baseline for the VQC comparison.
- **XGBoost:** tuned gradient boosting, the strongest classical contender.

## 3.5 Evaluation for imbalanced small data
- AUC-ROC as the primary metric; F1 and accuracy as secondary.
- Stratified k-fold cross-validation and held-out test sets.

## 3.6 Data leakage: the central methodological hazard
- Preprocessing, feature selection, and resampling fit only on training folds.
- Foreshadows the v04→v06 evolution detailed in Chapter 6.
