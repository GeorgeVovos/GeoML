# Chapter 8 — Experimental Design & Statistical Methodology

*(Target: ~11 pages)*

## 8.1 Cross-validation protocol
- Stratified 5-fold CV on the training partition; fixed held-out test set.
- Per-fold refitting of all preprocessing to prevent leakage.

## 8.2 Metrics and reporting standards
- Primary: AUC-ROC. Secondary: F1, accuracy.
- Reporting mean ± std across folds; per-fold tables in Appendix B.

## 8.3 Why naïve paired t-tests fail on k-fold CV
- Overlapping training sets violate independence and understate variance.
- The Nadeau–Bengio corrected resampled t-test
  (`shared/stats_utils.corrected_resampled_ttest`).

## 8.4 Effect sizes and non-parametric tests
- Cohen's d (`cohens_d`) reported alongside every p-value.
- Wilcoxon signed-rank (`wilcoxon_signed_rank`) as a non-parametric check.
- McNemar's test (`mcnemars_test`) on held-out predictions.

## 8.5 Multiple-comparison control
- Holm–Bonferroni step-down correction (`holm_bonferroni`) for family-wise error.

## 8.6 Threats to validity
- Internal: leakage, tuning asymmetry, seed sensitivity.
- External: single dataset (GSE76809), microarray platform, multi-tissue
  confounds.
- Construct: simulator vs hardware, AUC vs clinical utility.
- Mitigations mapped to each threat (per-fold refitting, parameter matching,
  corrected statistics, encoding ablation).
