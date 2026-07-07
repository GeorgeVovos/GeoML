# Chapter 10 — What Drives VQC Competitiveness? Encoding Ablation (v09)

*(Target: ~12 pages)*

## 10.1 Motivation
- Isolate the encoding as the only changed variable; freeze architecture, depth,
  post-net, and training schedule.

## 10.2 The five-encoding comparison
- angle, dense-angle, amplitude, IQP, data-reuploading.
- Each encoding is dropped into the identical encoding-agnostic VQC so that any
  performance difference is attributable to the feature map alone.

## 10.3 Results
| Encoding | Mean AUC | Std AUC | vs Reuploading |
|----------|----------|---------|----------------|
| data_reuploading | **0.788** | 0.072 | Reference |
| iqp | 0.648 | 0.115 | No (p>0.05) |
| amplitude | 0.587 | 0.085 | Yes (p=0.049) |
| angle | 0.548 | 0.088 | Δ ≈ 0.24 |
| dense_angle | 0.487 | 0.194 | High variance |
- Source: `v09/results/v09_encoding_ablation.json`.

## 10.4 The dense-angle failure
- Dense-angle loads 8 of 16 features yet underperforms plain angle.
- Implication: **per-layer reuploading**, not feature density, drives performance.

## 10.5 Documented anomalies and caveats (honest error analysis)
- Fixed encodings received StandardScaler z-scores rather than [0,1]-scaled
  inputs (angle mis-scaling).
- Validation fold reused for early-stopping and reporting → optimistic AUCs.

## 10.6 Interpretation
- The competitive edge is a *learned classical-style feature map*, not a quantum
  phenomenon — directly supporting hypothesis **H2**.
