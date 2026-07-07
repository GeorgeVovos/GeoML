# Abstract

*(Draft — ~300 words)*

Machine learning is increasingly central to modern drug development, from target
identification and biomarker discovery to patient stratification and
treatment-response prediction. In parallel, quantum machine learning (QML) has
been proposed as a route to computational advantage on the small, noisy,
high-dimensional datasets that characterise biomedicine. This dissertation asks
a deliberately falsifiable question: *on real transcriptomic data, does a
variational quantum classifier offer any measurable advantage over well-tuned
classical machine learning?*

We study Systemic Sclerosis (Scleroderma), a rare, heterogeneous autoimmune
fibrotic disease with substantial unmet therapeutic need and rich public
gene-expression resources. Using the multi-tissue GSE76809 cohort (266 samples,
228 Systemic Sclerosis vs 38 healthy), we
build a leakage-safe classification pipeline — log2 transformation, quantile
normalisation, variance filtering, per-fold ANOVA feature selection, PCA, and
per-fold SMOTE — and benchmark a data-reuploading variational quantum classifier
(implemented in PennyLane/PyTorch) against parameter-matched multilayer
perceptrons, tuned XGBoost, RBF support-vector machines, and L1 logistic
regression.

Across a progressively fairer experimental design we find **no robust
quantum advantage**. After correcting for data leakage and matching trainable
parameter counts, the quantum classifier becomes *competitive* but never
statistically superior to tuned classical models, with XGBoost consistently the
strongest. A controlled encoding ablation shows that the quantum model's
competitiveness derives almost entirely from the **data-reuploading feature
map** rather than from any inherently quantum property.

The central contribution is methodological: a reproducible, statistically
rigorous framework — including the Nadeau–Bengio corrected resampled t-test and
Holm–Bonferroni correction — for evaluating QML claims honestly. We argue that
much reported "quantum advantage" in biomedical ML reflects benchmarking
artefacts, and we distil a fairness checklist for future work.

**Keywords:** quantum machine learning, drug development, Systemic Sclerosis,
gene expression, variational quantum classifier, data reuploading, benchmarking.
