# Chapter 6 — Data & Preprocessing Pipeline

*(Target: ~12 pages)*

## 6.1 Dataset acquisition tooling
- `search_geo.py`: querying NCBI E-utilities for SSc datasets.
- `download_geo.py`: parsing GEO series into expression matrices + metadata.
- The curated Tier 1 / Tier 2 GEO catalogue (see Appendix F).

## 6.2 Primary dataset: GSE76809
- Multi-tissue SuperSeries; 266 labelled samples on platform GPL6480.
- Class balance: 228 SSc vs 38 Healthy (~6:1 imbalance).
- Tissues: skin, lung, blood (PBMCs), esophagus.

## 6.3 Label assignment and metadata harmonisation
- `assign_labels(meta)`: regex over title / disease-state / case-control fields.
- Handling heterogeneous metadata schemas within the GSE76809 SuperSeries.

## 6.4 The leakage-safe pipeline
- Raw CSV (genes × samples) → platform + labelled-sample filter.
- Drop NaN gene columns → transpose → log2 + pseudocount.
- Quantile normalisation → top-50% variance filter (~27k genes).
- 80/20 stratified train/test split.
- **Per-fold** ANOVA F-test → top-16 features → StandardScaler → PCA (16→6).
- MinMax scaling to [0, π] (angle) and unit-norm scaling (amplitude).
- Reference: `v06/preprocess_gse76809.py`, `build_fold_features(...)`.

## 6.5 Per-fold SMOTE (the leakage fix)
- v04 problem: SMOTE before the split contaminates validation.
- v06 fix: BorderlineSMOTE applied only inside each training fold.
- `k_neighbors` capped for the small minority class.

## 6.6 Reproducibility
- Fixed random seeds; shared utilities in `GSE76809Examples/shared/`.
- Output shapes documented for each model family (raw/scaled/PCA/norm).
