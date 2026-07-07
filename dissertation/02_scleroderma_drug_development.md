# Chapter 2 — Biomedical Background: Scleroderma & Drug Development

*(Target: ~12 pages)*

## 2.1 Systemic Sclerosis: pathophysiology
- Autoimmunity, vasculopathy, and progressive fibrosis.
- Diffuse vs limited cutaneous subtypes; organ involvement and prognosis.
- Clinical measures (mRSS, autoantibody profiles) and molecular heterogeneity.

## 2.2 The drug-development pipeline and computational touchpoints
- Discovery → preclinical → clinical phases → approval.
- Where ML adds value: target ID, biomarker discovery, stratification, endpoint
  and response prediction, trial enrichment.

## 2.3 Gene-expression profiling and transcriptomics
- Microarray vs RNA-seq; probes, platforms, normalisation.
- Interpreting expression matrices (genes × samples).

## 2.4 The GEO / NCBI ecosystem
- Series (GSE), platforms (GPL), samples (GSM); metadata conventions.
- Tooling in this project: `search_geo.py`, `download_geo.py`.
- Intrinsic molecular subsets of SSc skin (inflammatory, fibroproliferative,
  limited, normal-like).

## 2.5 SSc as a machine-learning problem
- Primary task in this thesis: SSc-vs-Healthy binary classification.
- Related tasks: subtype discovery, treatment-response phenotyping.
- Challenges: small n, large p, imbalance, multi-tissue confounds.

## 2.6 Why this matters for therapeutics
- Patient stratification for trial enrichment.
- Response prediction and endpoint surrogates.
- Target and pathway discovery (TGF-β, interferon, plasma-cell signatures).
- Framing: this thesis evaluates whether QML can strengthen these pipelines.
