# Dissertation — Quantum Machine Learning for Drug Development

A rigorous benchmark of variational quantum classifiers against classical
baselines on Systemic Sclerosis (Scleroderma) gene-expression data.

**Target length:** 150–200 pages.

## Structure & chapter overview

| File | Chapter | Pages | What it covers |
|------|---------|-------|----------------|
| [00_front_matter.md](00_front_matter.md) | Front matter | 12–15 | Title page, declarations, list of abbreviations, and a glossary of quantum-computing terms aimed at readers from either the biology or the physics side. |
| [00_abstract.md](00_abstract.md) | Abstract | 1 | A one-page summary of the research question, the Systemic Sclerosis benchmark, and the headline "no robust quantum advantage" finding. |
| [01_introduction.md](01_introduction.md) | 1. Introduction | 10 | Motivation for the study, why Scleroderma was chosen, the research questions, hypotheses H1–H2, and the thesis contributions. |
| [02_scleroderma_drug_development.md](02_scleroderma_drug_development.md) | 2. Scleroderma & Drug Development | 12 | The biology of Systemic Sclerosis, the drug-development pipeline, and why gene-expression profiling is framed here as a machine-learning problem. |
| [03_classical_ml.md](03_classical_ml.md) | 3. Classical ML for Gene Expression | 9 | The small-n, large-p regime, feature selection and dimensionality reduction, class imbalance and SMOTE, and the classical baseline models used throughout. |
| [04_quantum_ml.md](04_quantum_ml.md) | 4. Foundations (Linear Algebra, PyTorch, PennyLane) & QML | 16 | A linear-algebra primer for quantum states, the fundamentals of quantum computing and variational circuits, and the practical basics of PyTorch and PennyLane that power every model. |
| [05_related_work.md](05_related_work.md) | 5. Related Work | 9 | Prior quantum machine learning on omics and biomedical data, reported quantum advantages and their frequent methodological caveats, and the gap this thesis fills. |
| [06_data_preprocessing.md](06_data_preprocessing.md) | 6. Data & Preprocessing | 12 | GEO data acquisition, the GSE76809 cohort, and the leakage-safe, per-fold preprocessing pipeline (normalisation, feature selection, PCA, and SMOTE). |
| [07_model_architectures.md](07_model_architectures.md) | 7. Model Architectures | 12 | The classical baselines, the data-reuploading variational quantum classifier, the quantum kernel method, and the parameter-matching that makes the comparison fair. |
| [08_experimental_design_stats.md](08_experimental_design_stats.md) | 8. Experimental Design & Statistics | 11 | The cross-validation protocol, evaluation metrics, the Nadeau–Bengio corrected resampled t-test, effect sizes and multiple-comparison correction, and the threats to validity. |
| [09_baseline_benchmark.md](09_baseline_benchmark.md) | 9. Baseline Benchmark (v06) | 14 | The fair v06 benchmark comparing quantum against classical models, the headline results, and the statistical verdict of no robust quantum advantage. |
| [10_encoding_ablation.md](10_encoding_ablation.md) | 10. Encoding Ablation (v09) | 12 | Isolating the encoding as the only variable and showing that data reuploading dominates, making it the true driver of the quantum classifier's performance. |
| [11_discussion.md](11_discussion.md) | 11. Discussion | 12 | Answering hypotheses H1–H2, explaining why rigorous benchmarking overturns optimistic claims, the value of honest negative results, and the study's limitations. |
| [12_conclusions.md](12_conclusions.md) | 12. Conclusions & Future Work | 9 | A summary of contributions, a reusable QML fairness checklist, and future directions for quantum-assisted drug development. |
| [appendices.md](appendices.md) | Appendices A–F | 15–20 | Hyperparameter grids, full per-fold result tables, circuit diagrams and encoding definitions, statistical-test derivations, reproducibility details, and the curated GEO dataset catalogue. |
| [references.md](references.md) | References | — | A seeded bibliography spanning Systemic Sclerosis, classical machine learning, quantum machine learning, and statistical methodology. |

## Experiment-to-chapter mapping

| Repository folder | Chapter |
|-------------------|---------|
| `GSE76809Examples/v06` | Ch. 9 |
| `GSE76809Examples/v09` | Ch. 10 |

## Notes
- Each chapter file contains section-level bullet points to expand into prose.
- Results tables reference the JSON files under each `vNN/results/` folder.
- Convert to LaTeX or Word once the narrative is stable; Markdown is the drafting format.
