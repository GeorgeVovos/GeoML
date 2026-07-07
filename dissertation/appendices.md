# Appendices

## Appendix A — Hyperparameter grids and tuned values
- XGBoost grid: max_depth {2,3,4}, n_estimators {50,100,150},
  learning_rate {0.05,0.1,0.2}, min_child_weight {1,3,5}.
- Logistic regression: penalty=l1, C ∈ {0.01,0.1,1.0,10.0}, class_weight=balanced.
- SVM: RBF, tuned gamma via inner CV.
- VQC: 4 qubits, 8 layers, lr=0.005, Adam + cosine annealing, 80 epochs,
  batch=24, early-stopping patience=15, grad-clip=1.0.

## Appendix B — Full results tables
- Per-fold AUC/F1/accuracy for every model in the v06 benchmark and the v09
  encoding ablation.
- Source JSON: `v06/results/`,
  `v09/results/v09_encoding_ablation.json`.

## Appendix C — Circuit diagrams and encoding definitions
- Data-reuploading circuit schematic (encoding → variational → entangle → measure).
- Definitions/pseudocode for angle, dense-angle, amplitude, IQP, reuploading.
- Source: `v09/quantum_encodings.py`.

## Appendix D — Statistical test derivations
- Nadeau–Bengio corrected resampled t-test derivation.
- Cohen's d, Wilcoxon signed-rank, McNemar's test, Holm–Bonferroni.
- Source: `shared/stats_utils.py`.

## Appendix E — Reproducibility
- Environment (`requirements.txt`), Python version, seeds, run times.
- Code map for versions v06 and v09 and the `shared/` package.
- Hardware: CPU-based `default.qubit` simulator.

## Appendix F — Curated GEO SSc dataset catalogue
- Tier 1 / Tier 2 datasets with sample counts, platforms, tissues, PMIDs.
- Reproduced from the project `README.md`.
