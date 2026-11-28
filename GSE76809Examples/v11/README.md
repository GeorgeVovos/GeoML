# v11 — Corrected protocol

## Goal

v06–v09 were the experiments of the dissertation until November 2026. A
review then found problems that editing the text cannot fix, because they are
in the code. v11 runs the same models with all of them corrected. The
dissertation now reports v11 (Chapter 6) and quotes v06–v09 as "the original
protocol", for comparison.

The defect codes are those of Table 16 of the dissertation.

| Problem | v06–v09 | v11 |
|---|---|---|
| Same patients on both sides of the splits (D17) | Splits per sample: 37 of the 54 held-out samples and 27–32 of each fold's samples share a patient with the training part | Every split by patient (`StratifiedGroupKFold`), including the inner tuning folds of the classical models and the early-stopping split |
| Labelling gap (D12) | 266 samples, 38 controls, no blood control: 42 blood cases faced no blood control | 280 samples, 52 controls (12 blood, 13 oesophagus, 27 skin); folds stratified on label × tissue; AUC reported within each tissue and against a tissue-only baseline |
| Too few controls for the comparison | One 5-fold CV | 5 × 5 repeated CV; corrected repeated-CV t-test; 95% confidence intervals |
| Test set chose the stopping epoch (D13) | The held-out run's early stopping monitored the test set; the folds' monitored the scored fold | Early stopping on an inner patient-grouped fifth of the training data; no model is trained, tuned or stopped on scored data (two limits of the preprocessing remain: *Limits found later*) |
| Best checkpoint not restored (D14) | `state_dict().copy()` is shallow, so the "restore" did nothing | `copy.deepcopy`, restored |
| Seed noise | One seed per fold | A new seed for each of the 25 splits; the held-out run from 5 seeds |
| Kernel comparison not like-for-like (D5, tuning) | Kernel inputs in [0, π], so the ZZ products wrap around 2π; C fixed at 10 while the SVM is tuned | Inputs in [0, √(2π)], test points clipped; C tuned by the same grouped inner CV as the SVM |
| Encoding study cannot attribute the cause | Five encodings; the reference differs from the others in two ways at once | Plus a 2×2 design: the reference's projection learned or frozen × loaded once or at every layer |
| Probes in ascending order (D4) | The fixed encodings read the weakest of the 16 probes | Strongest first |
| SVM calibration artefact (D16) | Ranked by Platt probabilities | Ranked by the decision function |
| Held-out run unlike the folds | No synthetic balancing | The same balancing as in the folds |

The shot-free simulation (D8) is kept. It was expected to favour the quantum
models; v14 measured this for one simple noise model and found it only in part.

## The data, by patient

The patient key comes from the sample titles (`data_v11.patient_v11`): one
rule per GEO sub-series. The scleroderma skin biopsies of the mycophenolate
study (`SScMH_NN`) span two sub-series (baseline to 12 months, and 24
months), and the 24-month one has no `subject` field, so the title is the
only link. In the blood series the numbering is per group (`LSSC_..._Pat19`
and `Normal_..._Pat19` are different people).

| Tissue | Cases (patients) | Controls (patients) |
|---|---|---|
| Blood | 42 (36) | 12 (10) |
| Oesophagus | 33 (16) | 13 (7) |
| Skin | 153 (44) | 27 (17) |
| **All** | **228 (96)** | **52 (34)** |

280 samples from 130 patients. The held-out set is one fifth of the
patients, chosen by a rule that looks only at labels, tissues and sizes:
56 samples, 11 controls (2 blood, 3 oesophagus, 6 skin). The training pool
of 224 samples is split 5 times into 5 folds of 44–46 samples with 8 or 9
controls each. `results/splits.json` lists every split.

## How to run

```powershell
# from GSE76809Examples\v11, in the jup environment
python launch.py --out results --workers 14     # 7 hours on a 20-core i7-13850HX
python merge.py --out results                    # statistics -> results/SUMMARY.md
python launch.py --out smoke --smoke             # 4-epoch test of every task type
```

`launch.py` runs 346 single-threaded tasks (one model group on one
split each), most important first: held-out set and cross-validation,
learning curve, sample efficiency, then the ablation one repeat at a time.
Each task writes `results/parts/<task>.json`. A re-run skips finished tasks,
so an interrupted run resumes. `run_info.json`, `code_changes.patch`,
`code_snapshot/` and `pip_freeze.txt` record the code and the environment of
the run.

## Results (run of 18–19 November 2026)

`results/SUMMARY.md` has every table; `results/v11_results.json` every
number. In short (5 × 5 CV by patient; v06 values in brackets):

| Model | CV AUC | Held-out AUC |
|---|---|---|
| RBF SVM | 0.748 (0.812) | 0.711 (0.872) |
| XGBoost | 0.743 (0.892) | 0.687 (0.938) |
| VQC | 0.732 (0.803) | 0.683 (0.851) |
| MLP | 0.718 (0.798) | 0.755 (0.897) |
| L1 logistic regression | 0.674 (0.832) | 0.717 (0.804) |
| Quantum kernel | 0.669 (0.570) | 0.574 (0.707) |

- **No comparison is significant.** The 95% intervals of the VQC's differences from the classical models are about ±0.10.
- **The VQC is level with XGBoost, the SVM and the MLP.**
- **Oesophagus is near chance for every model.**
- **No encoding contrast and no 2×2 effect of the ablation is significant.**
- **The drop is mostly the patient splits plus the 14 added controls** (`decompose_fast.py`).

## Limits found later

Two limits of this run were pointed out by reviews after it, and later
versions measure them. Neither changes a number of this run.

- Stages 3 to 6 of the preprocessing (probes without a missing value, log
  transform, quantile normalisation, variance filter) are fitted on all 280
  samples. They use no label, but they see the samples on which the models
  are scored. v14 fits them inside the splits.
- Stages 8 to 11 (selection of the 16 probes, standardisation, PCA, scaling)
  are fitted on the training part of a split, before the inner splits that
  tune and stop the models (defect D18 of the dissertation). v13 fits them
  inside the inner splits; v14 does so together with stages 3 to 6.

With every stage inside the inner splits (v14) no model changes detectably
and no comparison becomes detectable, but the quantum classifier scores
0.6869 instead of 0.7318 and is fifth of the six models. v12 adds two control
models and an analysis without the follow-up biopsies.

## What is reused

v11 has no model code of its own. It calls the v06 models and the v09
encoding VQC with options that were added for it. Every option defaults to
the earlier behaviour, and the earlier results still reproduce exactly
(checked on 18 November 2026 for the held-out MLP, XGBoost, SVM and logistic
regression, and on fold 1 for the v06 VQC and v09's angle encoding).

| File | Options added |
|---|---|
| `v06/preprocess_gse76809.py` | `build_fold_features(descending, pca_range, clip_pca)` |
| `v06/model_quantum_vqc.py`, `v06/model_classical_mlp.py`, `v09/model_quantum_vqc.py` | `stop_data`, `restore_best`, `early_stopping` |
| `v06/model_classical_svm.py` | `score="decision"`, `groups` |
| `v06/model_classical_xgb.py`, `shared/model_classical_logreg.py` | `groups` |
| `v06/model_quantum_kernel.py` | `tune_C`, `groups`, `symmetric_fast` |
| `v09/quantum_encodings.py` | `projection_once` and the frozen variants |

## Files

| File | Purpose |
|---|---|
| `data_v11.py` | Labels, tissue and patient key; cached preprocessing; the patient-grouped splits; seeds |
| `run_task.py` | Runs one task and writes its result file |
| `launch.py` | Runs all tasks in parallel, resumable |
| `merge.py` | Statistics and `SUMMARY.md` |
| `decompose_fast.py` | Separates the two corrections that change the task (labels, patient splits) with the fast models; `results/decomposition.json` |
