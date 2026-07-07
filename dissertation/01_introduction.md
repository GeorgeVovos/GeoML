# Chapter 1 — Introduction

*(Target: ~10 pages)*

## 1.1 Motivation
- The cost, duration, and high attrition of modern drug development.
- Computational touchpoints where ML reduces risk: target identification,
  biomarker discovery, patient stratification, treatment-response prediction.
- The data reality of biomedicine: small cohorts, high dimensionality (tens of
  thousands of genes), class imbalance, batch/platform heterogeneity.

## 1.2 Why Systemic Sclerosis / Scleroderma?
- A rare, heterogeneous autoimmune fibrotic disease with high mortality and
  limited disease-modifying therapies.
- Diffuse vs limited cutaneous subtypes; multi-organ involvement (skin, lung,
  blood, esophagus).
- Rich public transcriptomic resources on GEO enabling ML research.
- Direct relevance to drug development: molecular subtyping, response prediction.

## 1.3 The quantum-computing promise
- Superposition and entanglement as sources of representational power.
- The "quantum advantage" hypothesis for ML, especially in small-data regimes.
- The gap between theoretical promise and demonstrated empirical benefit.

## 1.4 Problem statement
- Central question: *Does QML offer any measurable, statistically defensible
  advantage over well-tuned classical ML on real, small, high-dimensional
  biomedical data?*

## 1.5 Research questions and hypotheses
- **H1 (raw advantage):** A VQC outperforms classical baselines on SSc-vs-Healthy
  classification.
- **H2 (encoding driver):** Observed VQC performance is explained by the
  data-reuploading encoding rather than quantum properties.

## 1.6 Contributions
- A fully leakage-free, parameter-matched, statistically rigorous QML-vs-classical
  benchmark on real SSc data (v06).
- A controlled quantum-encoding ablation isolating the true driver of
  performance (v09).
- Honest, well-documented negative results and a reusable fairness checklist.

## 1.7 Thesis structure
- Overview of Parts I–IV and how the two experimental chapters map to repository
  versions v06 and v09.
