# v09 — Encoding Ablation

> **Status (28 November 2026).** Run on the original protocol, whose defects
> [v11](../v11/README.md) corrects. v11 repeats the ablation on the
> corrected data, with three more encodings: there no encoding differs
> detectably from the reference, amplitude encoding included. The
> [main README](../../README.md) describes every version.

## Goal

v01 → v03 jumped from AUC 0.57 to 0.99 while changing seven things at
once: feature selection, SMOTE policy, encoding, circuit depth, post-net,
threshold strategy, and CV folds. That makes the v01→v03 narrative *not*
an attribution — you cannot honestly say "amplitude encoding caused it."

v09 fixes that by **freezing everything except the encoding**. Same v06
pipeline, same 4-qubit / 8-layer / 12-feature post-net, same training
budget, same per-fold preprocessing — only the encoding stage of the
quantum circuit changes.

## Encodings compared

| Encoding              | Qubits | Data per layer | What it tests                       |
|-----------------------|--------|----------------|-------------------------------------|
| `angle`               | 4      | once (start)   | v01-style baseline (1 feature/qubit) |
| `dense_angle`         | 4      | once (start)   | 2 features/qubit via RY+RZ          |
| `amplitude`           | 4      | once (start)   | v03/v04-style "compression"         |
| `iqp`                 | 4      | once (start)   | Hadamard + RZ + ZZ feature map      |
| `data_reuploading`    | 4      | every layer    | v06 baseline (reference)            |

Variational layers and measurements are *identical* across all five runs.
The only difference is how the 16 input features become qubit rotations.

`dense_angle` is a stronger version of `angle`: instead of loading one
feature per qubit (4 features total, the v01-style bottleneck), it packs
**two features per qubit** on orthogonal axes — `RY(x_{2q})` followed by
`RZ(x_{2q+1})` — loading the first **8** of the 16 features into the same
4-qubit register without adding qubits or trainable encoding weights. It
isolates the effect of *encoding density* alone.

## Why this matters

If `data_reuploading` is the best encoding by a clear margin, you can
honestly attribute v06's quantum performance to the encoding strategy
rather than to any of the other six things that changed v01→v06.

If two encodings tie, that is evidence the encoding choice is *not* the
operative factor and should be reported as such.

## How to run

```powershell
cd GSE76809Examples\v09
python compare_encodings.py                       # all five encodings
python compare_encodings.py --encodings angle iqp # subset
```

Runtime: the original four-encoding run (`angle`, `amplitude`, `iqp`,
`data_reuploading`) took **~386 min (~6.4 h)** on CPU (`runtime_minutes`
in the results JSON), i.e. ~96 min per encoding for the 5-fold CV.
`dense_angle` was added afterwards in a separate run (`dense_angle_runtime_minutes`
≈ 16.8 min, `encodings_updated` 2026-05-31), so the five-encoding results
below come from two unseeded runs (see the reproducibility caveat below).

> **Updated 17 November 2026.** `results/` now holds a seeded run of the
> current code, with the `tanh` bounding (table directly below; details in
> [results/README.md](results/README.md)). The earlier run is in
> `results/old/`, and its table and interpretation follow further down.

## Results: seeded run of 17 November 2026 (current code)

Five-fold cross-validation, one process per encoding, seeds from
`shared/seed_utils.py`. Mean and sample standard deviation over the folds;
p-values from the corrected resampled t-test against `data_reuploading`,
with Holm over the four contrasts.

| Encoding           | Mean AUC | SD     | Difference | Holm p |
|--------------------|----------|--------|------------|--------|
| data_reuploading   | 0.8027   | 0.0450 | reference  | —      |
| iqp                | 0.7871   | 0.1007 | −0.0156    | 1.0000 |
| dense_angle        | 0.7594   | 0.1730 | −0.0432    | 1.0000 |
| angle              | 0.7557   | 0.0947 | −0.0470    | 1.0000 |
| amplitude          | 0.5141   | 0.0885 | −0.2886    | 0.0416 |

- Only amplitude encoding is clearly worse, at chance level, and it is the
  only contrast that survives Holm.
- With bounded inputs, angle, dense angle and IQP come within 0.05 of data
  re-uploading. In the earlier, unbounded run they trailed by 0.14 to 0.30.
  A control run with the same seeds and the bounding switched off
  (`python compare_encodings.py --no-tanh`, results in
  `results/control_no_tanh_20261117/`) gives 0.553, 0.506 and 0.666, within
  0.02 of the earlier run. The change comes from the bounding, not the seed.
- The data re-uploading arm reproduces the v06 cross-validation of the same
  run exactly (same seeds).
- Under the corrected protocol (v11) amplitude encoding does not fall to
  chance: 0.692 against 0.732 for the reference, not significant. The
  collapse seen here is therefore not a property of the encoding.

## Results: earlier run (unseeded, no tanh bounding; now `results/old/`)

| Encoding           | Mean AUC | Std AUC | Significant vs Data Reuploading? |
|--------------------|----------|---------|----------------------------------|
| data_reuploading   | 0.788    | 0.072   | Reference                        |
| iqp                | 0.648    | 0.115   | No                               |
| amplitude          | 0.587    | 0.085   | **Yes (p=0.049)**                |
| angle              | 0.548    | 0.088   | No                               |
| dense_angle        | 0.487    | 0.194   | No                               |

**Interpretation:**

- The `data_reuploading` encoding (used in v06) outperforms all other encodings by a large margin (Cohen's d > 1.3 for all comparisons).
- Only the difference between `data_reuploading` and `amplitude` encoding is statistically significant after Holm correction (p=0.049).
- **Why only amplitude, when `angle` and `dense_angle` have *larger* raw AUC gaps?** Significance here is driven by *consistency*, not gap size. `amplitude` loses on every fold by a similar amount (its Nadeau–Bengio p=0.012 is the smallest), whereas `angle` (std 0.088) and especially `dense_angle` (std 0.194) are noisier, so their larger mean gaps come with wider uncertainty and survive Holm correction as non-significant. With only 5 folds, none of the comparisons should be over-interpreted — the large, uniform effect sizes (d > 1.3) are the more reliable signal than the individual p-values.
- `dense_angle` (2 features/qubit) performs *worse* than plain `angle` (1 feature/qubit), with extremely high variance (std 0.194). Packing more features into single-shot rotations without layer-wise repetition does not help — the circuit cannot extract useful information from the extra rotations in a single pass.
- This strongly supports the claim that it is the **re-uploading** (layer-wise repetition) that drives performance, not merely the number of features encoded.

## Quantum vs Classical (context from v06, seeded run of 17 November 2026)

- XGBoost has the highest AUC (0.892 CV, 0.938 holdout). The VQC (0.803 CV, 0.851 holdout) is tied with the parameter-matched MLP (0.798 CV, 0.897 holdout) and has the smallest spread over the folds (SD 0.045). The MLP is ahead on accuracy and F1.
- No comparison of the VQC survives the corrected resampled t-test with Holm correction.
- On the learning curves the VQC is above the MLP and XGBoost at 10 % of the data, but below the L1 logistic regression; the SVM's stored 0.310 there is a calibration artefact (0.690 by its decision function, level with the VQC). The MLP is ahead at most larger fractions.
- Encoding: amplitude encoding falls to chance; with bounded inputs the other four encodings are within 0.05 of each other.

(The earlier, unseeded v06 run gave XGBoost 0.899 / 0.948 and the VQC 0.822 / 0.905; see `../v06/results/old/`.)

**Conclusion:**

- The VQC with data re-uploading is level with the parameter-matched MLP and the RBF SVM, but does not surpass tuned XGBoost on this dataset. With bounded inputs the encoding choice matters less than the earlier run suggested: only amplitude encoding is clearly worse.

## Files

| File                  | Purpose                                       |
|-----------------------|-----------------------------------------------|
| `quantum_encodings.py`| The five data-loading circuit fragments        |
| `model_quantum_vqc.py`| VQC parameterised by encoding name             |
| `compare_encodings.py`| 5-fold CV runner; writes results JSON          |

Preprocessing is reused from v06 (`sys.path` import).

## Output

`results/v09_encoding_ablation.json` with per-encoding 5-fold AUC plus
Wilcoxon + Nadeau-Bengio paired tests against `data_reuploading`.

## Reproducibility caveat

*Updated 17 November 2026: the ablation was re-run with both fixes; the
results are in `results/` and in the first table above. The paragraphs below
describe the earlier run, now in `results/old/`.*

**The earlier `results/v09_encoding_ablation.json` was produced before the
two fixes below.** The numbers in the "earlier run" table above therefore
reflect the *old* (unseeded, un-rescaled) code.

1. **Deterministic seeding (added).** The runner now calls `seed_everything`
   before preprocessing and passes a deterministic per-(fold, encoding)
   `init_seed` into `train_quantum_vqc`, mirroring v09C. Previously the VQC
   weight init (`torch.randn`) and batch shuffling (`torch.randperm`) were
   unseeded, so per-fold AUCs and the borderline Holm flag differed between
   machines/runs — and `dense_angle` was in fact run in a separate later
   session. With the old code a second machine/run could flip which encoding
   clears α = 0.05 (this happened in v09C between PC1 and PC2).

2. **Input bounding for single-shot encodings (added).** The non-reuploading
   encodings consume the same `StandardScaler` z-scores as the VQC input;
   `angle`/`dense_angle` multiply those z-scores by π, so any |z| > 1 used to
   wrap past ±π around the Bloch circle, confounding "single-shot encodings
   underperform" with a scaling artefact. The driver now applies `tanh` to
   the inputs for `angle`, `dense_angle` and `iqp` (bounding them to (-1, 1)
   before the π scaling); `data_reuploading` is exempt because its learned
   encoding weights already rescale the inputs, and `amplitude` keeps its
   unit-norm normalisation.

The re-run with both fixes (17 November 2026) did not confirm the large,
uniform effect sizes of the earlier run: only amplitude encoding stays far
behind the reference.
