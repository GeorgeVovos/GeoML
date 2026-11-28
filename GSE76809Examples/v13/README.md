# v13 — Answers to a review of the thesis

## Goal

A review of the thesis (November 2026) made seven points about the run of
v11. Three were corrections of wording. Four needed a computation:

1. **Nesting.** Stages 8 to 11 of the preprocessing (selection of 16 probes,
   standardisation, PCA, scaling) are fitted once on the training part of a
   split. The inner validation that tunes the classical models and the
   quantum kernel, and the inner split that stops the two neural models, then
   work on those features. The inner validation samples have therefore taken
   part, with their labels, in the choice of the features on which they are
   scored. The evaluation fold and the held-out set are not affected.
2. **Held-out intervals.** The bootstrap intervals of the held-out AUC
   resample samples, although a patient contributes several samples.
3. **Cost.** The times of the two quantum models are those of an
   implementation that executes one circuit per sample and one per kernel
   entry.
4. **Readout.** The thesis argued that single-qubit measurements are blind
   to the correlations between qubits.

v13 computes what each point asks for. It changes no file of v06–v12 and no
number of the v11 run. It uses v11's data, splits, seeds and model code, and
every task checks that it is on the splits of `v11/results/splits.json`.

**v13 was designed and run after the results of v11 and v12 were known.**
Nothing in it was pre-specified. It is an additional analysis: the thesis
keeps the numbers of v11 and reports v13 in Appendix C.

## What runs

`launch.py` runs 86 single-threaded tasks; each writes
`results/parts/<task>.json`.

| Tasks | Number | What |
|---|---|---|
| `nest:r{r}:k{k}:{vqc,other,qk}` | 75 | v11's cross-validation task on the same split, with stages 8 to 11 fitted inside the inner splits |
| `nest:holdout:{neural:s{s},classical,qk}` | 7 | The same for v11's held-out run |
| `cost:kernel` | 1 | The quantum-kernel arm of the final training run from state vectors, next to v06's circuit |
| `cost:vqc` | 1 | One epoch of the classifier with one circuit execution per sample (v06) and with one per batch |
| `readout` | 1 | The operator that each of the 12 single-qubit measurements returns for the state before the last ring |
| `check:stages` | 1 | Stages 8 to 11 as written in `nested.py` against the features of v11, on all 26 training parts |

**How the nesting is done** (`nested.py`). The model functions of v06 are
called as they are. While they run, the name `GridSearchCV` in their modules
points to a stand-in:

- *Tuned models* (XGBoost, RBF SVM, logistic regression, quantum kernel).
  Each candidate setting is scored on the three inner folds, with stages 8 to
  11 fitted on the inner training part alone. The chosen setting is then
  fitted on the features of the whole training part, as in v11. A model that
  keeps its setting therefore keeps its scores.
- *Neural models* (classifier and twin). The inner split is drawn first, with
  v11's seed. The stages are fitted on its fitting part; the early-stopping
  part and the evaluation fold are transformed with them. Here the features
  of the model change as well.

Every tuned-model task first runs the search of v11 through the same
stand-in and compares it with the stored result of v11.

**The held-out intervals** are computed in `summarise.py` from the stored
scores of v11: 2,000 resamples, seed 2026, patients drawn within their class,
each with all of his or her samples.

## Checks built into the tasks

- Every task: the held-out split equals the one of `v11/results/splits.json`.
- `nest`, tuned models: the search of v11 through v13's stand-in returns the
  stored setting and the stored scores of v11 (exactly; to 1e-9 for the
  kernel, which is computed from state vectors). True in all 25 splits and
  in the final training run, for all four models.
- `nest`, tuned models: where the nested search chooses v11's setting, the
  scores are v11's.
- `nest`, twin network: trained through v13's neural path without nesting, it
  returns v11's stored scores. True in all 25 splits and for the five seeds
  of the final training run.
- `check:stages`: largest difference between `nested.FoldStages` and v11's
  features over 26 training parts and their evaluation parts: 0.
- `cost:kernel`: 300 entries against v06's circuit (largest difference
  9e-16); the arm returns v11's C, AUC and held-out scores (1e-14).
- `cost:vqc`: the two circuits get the same initial weights; outputs before
  and after two epochs, and the parameters after them, agree to 2e-7.
- `readout`: the 12 operators are computed from the matrices of the ring and
  checked on v06's circuit with 20 random inputs and weights (4e-16).

## How to run

```powershell
# from GSE76809Examples\v13, after `conda activate jup`; v11\results must be there
python launch.py --out results --workers 26     # 44 minutes on a 20-core i7-13850HX
python summarise.py --out results               # statistics -> results/SUMMARY.md
python launch.py --out smoke --smoke            # 4-epoch test of every task type
```

The check and the two timing tasks run first, one after the other, before
the pool starts. A re-run skips finished tasks. `run_info.json`,
`launch_log.txt`, `code_snapshot/` and `pip_freeze.txt` record the run; the
package list is identical to the one of the v11 run. The per-task console
logs are excluded by `.gitignore`.

**The run of 22 November 2026 had two launches.** The first (15:02 to 15:45,
85 tasks) ran the timing tasks at its start, and a check of the stages was
run by hand next to `cost:vqc`. The check was then made a task of its own
(`check:stages`), and the second launch (15:47 to 15:48) ran it and repeated
`cost:kernel` and `cost:vqc` with nothing else running. The repeated timings
are the ones reported. The first ones are in `results/first_timing/` (5.7 s
for the kernel arm, 0.55 s for the batched epoch); the code of the first
launch is in `results/code_snapshot_first_launch/`. The `nest` tasks ran in
the first launch only; the code they use is the same in both snapshots.

## Results (run of 22 November 2026)

`results/SUMMARY.md` has every table and `results/v13_results.json` every
number. 86 tasks, none failed. The statistics are those of v11's `merge.py`:
the corrected repeated-CV t-test on the 25 paired differences, then Holm.

**1. Stages 8 to 11 inside the inner splits**

| Model | CV AUC, v11 | CV AUC, nested | Mean change | 95% interval of the change | Held-out, v11 | Held-out, nested |
|---|---|---|---|---|---|---|
| RBF SVM | 0.7484 | 0.7591 | +0.0108 | −0.054 to +0.075 | 0.7111 | 0.6929 |
| XGBoost | 0.7431 | 0.7400 | −0.0030 | −0.060 to +0.054 | 0.6869 | 0.7071 |
| VQC | 0.7318 | 0.7096 | −0.0222 | −0.167 to +0.123 | 0.6832 | 0.6525 |
| MLP | 0.7184 | 0.7195 | +0.0011 | −0.142 to +0.144 | 0.7552 | 0.6574 |
| L1 logistic regression | 0.6745 | 0.6622 | −0.0123 | −0.058 to +0.034 | 0.7172 | 0.7333 |
| Quantum kernel | 0.6688 | 0.6763 | +0.0075 | −0.057 to +0.072 | 0.5737 | 0.5879 |

| Pair | Mean difference, v11 | p, v11 | Mean difference, nested | 95% interval | p | Holm |
|---|---|---|---|---|---|---|
| Quantum kernel − XGBoost | −0.0743 | 0.3117 | −0.0638 | −0.197 to +0.069 | 0.3333 | 1 |
| Quantum kernel − RBF SVM | −0.0796 | 0.2425 | −0.0829 | −0.223 to +0.057 | 0.2340 | 1 |
| VQC − Quantum kernel | +0.0630 | 0.3657 | +0.0333 | −0.153 to +0.220 | 0.7157 | 1 |
| VQC − XGBoost | −0.0113 | 0.8102 | −0.0304 | −0.175 to +0.115 | 0.6685 | 1 |
| VQC − MLP | +0.0134 | 0.7635 | −0.0099 | −0.083 to +0.063 | 0.7815 | 1 |
| VQC − RBF SVM | −0.0166 | 0.7157 | −0.0496 | −0.197 to +0.097 | 0.4934 | 1 |

No comparison is detectable, as in v11. The change of no model can be told
from zero. Four of the five comparisons of a quantum with a classical model
move against the quantum model, so nothing indicates that the missing nesting
had worked against the quantum models.

The p-values of the table are those of the corrected test, before Holm; the
smallest are 0.2425 (v11) and 0.2340 (nested). The uncorrected paired t-test,
which counts the 25 overlapping splits as independent, puts three of the six
comparisons below 0.05 in v11 (smallest p 0.0036) and two in the nested run
(smallest p 0.0031).

The inner estimates are another matter:

| Model | Inner AUC, search of v11 | Inner AUC, nested | AUC on the evaluation fold (v11) | Splits with v11's setting |
|---|---|---|---|---|
| RBF SVM | 0.8364 | 0.7322 | 0.7484 | 3 of 25 |
| XGBoost | 0.8175 | 0.7200 | 0.7431 | 2 of 25 |
| L1 logistic regression | 0.7871 | 0.6621 | 0.6745 | 9 of 25 |
| Quantum kernel | 0.7082 | 0.6326 | 0.6688 | 5 of 25 |
| VQC, early-stopping part | 0.8328 | 0.7482 | 0.7318 | |
| MLP, early-stopping part | 0.8524 | 0.7388 | 0.7184 | |

The inner estimates of v11 were 0.08 to 0.12 AUC too high, and the nested
search chooses another setting in most splits. The thesis reports none of the
inner estimates as a performance. Of the 16 probes selected on the whole
training part, 8.6 on average (3 to 12) are also selected on the fitting part
of the inner split alone.

**2. Held-out intervals** (56 samples of 25 patients: 18 with cases, 7
controls; scores of v11, first seed of the two neural models)

| Model | AUC | 95% interval, samples resampled (v11) | 95% interval, patients resampled |
|---|---|---|---|
| RBF SVM | 0.7111 | 0.5333 to 0.8687 | 0.5167 to 0.8995 |
| XGBoost | 0.6869 | 0.4444 to 0.8930 | 0.4153 to 0.9158 |
| VQC | 0.6424 | 0.4222 to 0.8485 | 0.3594 to 0.9205 |
| MLP | 0.6737 | 0.4626 to 0.8717 | 0.4305 to 0.8980 |
| L1 logistic regression | 0.7172 | 0.5333 to 0.8828 | 0.4984 to 0.9359 |
| Quantum kernel | 0.5737 | 0.3899 to 0.7414 | 0.3860 to 0.7892 |

Every interval widens, by 0.05 to 0.13. The AUC is a count out of 45 × 11 =
495 pairs, and a tied pair counts one half: the MLP gives 12 cases and 2
controls a score of exactly 1, 25 pairs are tied, and its AUC is 333.5/495.

**3. Cost** (final training run; one thread, nothing else running)

| Quantity | Value |
|---|---|
| Quantum kernel in v11: one circuit per entry, 14 tasks at a time | 2,457 s (65.1 ms per entry) |
| The same circuit on the idle machine | 23.5 ms per entry, 887 s for the 37,744 entries |
| The two matrices from state vectors: 504 state preparations for the 280 samples | 5.18 s |
| The whole kernel arm from state vectors | 5.29 s |
| Its classical twin (tuned RBF SVM) | 0.18 s |
| Classifier, one epoch on 292 rows, one circuit execution per sample (v06) | 9.63 s |
| The same epoch, one circuit execution per batch of 24 | 0.47 s |
| The same epoch of the twin network | 9.8 ms |

The kernel arm from state vectors takes about 30 times the time of its twin
(v11: 6,800 times), and an epoch of the batched classifier about 50 times
that of its twin (per sample: about 990 times). The two quantum models stay
slower than their twins; the size of the ratio belongs to the
implementation. Neither shortcut exists on a quantum device.

The state-vector code prepares the 224 training states twice, once for each
matrix: 224 + 56 + 224 = 504 preparations. With the training states kept,
280 would do, and the arm would be faster than the 5.3 s measured; that
variant was not timed here. v14 timed it: 3.07 s for the whole arm, about 18
times its twin.

**4. Readout**

Each single-qubit Pauli operator measured after the last ring of CNOT gates
equals one product of Pauli operators on the state before the ring
(leftmost letter: qubit 0):

| Qubit | Z | X | Y |
|---|---|---|---|
| 0 | IZZZ | XXII | XYZZ |
| 1 | ZZII | IXXI | ZYXI |
| 2 | ZZZI | IIXX | ZZYX |
| 3 | ZZZZ | XXIX | −YYZY |

Four products act on two qubits, four on three and four on all four. The
readout of the classifier is therefore not blind to correlations between
qubits. The ring fixes which 12 of the 255 Pauli products are read; the
trained rotations before it set the basis in which they are read. What v12
measured stays true: the entanglement at the readout shortens each qubit's
Bloch vector (mean length 0.47 with the ring, 1 without).

## Corrections of 22 November 2026, after a second review

No task was run again. `summarise.py` was changed and run again on the stored
task results: `results/v13_results.json` has 14 new fields, and no value
changed.

- **A wrong label.** `results/SUMMARY.md` said "Smallest uncorrected p:
  reported 0.2425, nested 0.2340". These are the smallest p-values of the
  corrected test, before Holm. `summarise.py` now says so. It also adds the
  uncorrected paired t-test: `p_uncorrected` for each comparison, and
  `uncorrected_test` with the smallest value and the number below 0.05.
- **The count of state vectors.** This file, the summary and two comments of
  `cost.py` said that the kernel is computed from the state vectors of the
  280 samples, that is, one each. `nested.kernel_from_states` prepares the
  states of both of its arguments, so the training states are prepared for
  each of the two matrices: 504 preparations. The scores are not affected,
  and the times are those of the code as it ran. `summarise.py` adds
  `state_preparations`; the field `state_vectors` of the task result counts
  the samples.
- **`cost.py`.** Only the two comments changed, and no statement.
  `results/code_snapshot/cost.py` is the file as it ran.

## Limits

- Post hoc: designed after the results of v11 and v12 were known.
- The nested run has the detection limit of v11, about 0.1 AUC.
- For the two neural models the nested run changes two things at once: the
  early-stopping part no longer takes part in the choice of the features,
  and the features come from four fifths of the training part.
- For the tuned models the chosen setting is fitted on the features of the
  whole training part, as in v11.
- Stages 3 to 6 of the preprocessing stay as in v11: fitted on all 280
  samples, without the labels. v14 fits them inside the splits as well.
- The intervals with patients resampled hold the trained model fixed; with 7
  control patients they are coarse.
- The times are single measurements on one machine. The two sets of timings
  of this run differ by up to 15%.
- The state-vector kernel prepares the training states twice (504
  preparations for 280 samples). The time with the states kept was not
  measured here; v14 measures it.
