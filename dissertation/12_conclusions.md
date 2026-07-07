# Chapter 12 — Conclusions & Future Work

*(Target: ~9 pages)*

## 12.1 Summary of contributions
- A leakage-free, parameter-matched, statistically rigorous QML-vs-classical
  benchmark on real Systemic Sclerosis gene-expression data (v06).
- A controlled encoding ablation isolating data reuploading as the driver (v09).
- Well-documented negative results and a reusable methodology.

## 12.2 Practical recommendations — a QML fairness checklist
- Fit all preprocessing and resampling inside CV folds.
- Match trainable-parameter counts across quantum and classical models.
- Tune classical baselines as hard as the quantum model.
- Use corrected statistical tests (Nadeau–Bengio) and effect sizes.
- Apply multiple-comparison correction (Holm–Bonferroni).
- Ablate the encoding before claiming a quantum effect.
- Report noise/hardware realism, not just noiseless simulation.

## 12.3 Future directions
- Larger-qubit circuits and real quantum hardware runs.
- Cross-dataset replication and small-data sample-efficiency studies.
- RNA-seq and single-cell datasets; multi-omics integration.
- Treatment-response and longitudinal endpoints (e.g. SCOT, MMF cohorts).
- Quantum generative models for molecular design.
- Problem-tailored / learned quantum feature maps.

## 12.4 Closing remarks
- QML is promising but not yet advantageous for small biomedical transcriptomics;
  rigorous benchmarking must precede any advantage claim.
