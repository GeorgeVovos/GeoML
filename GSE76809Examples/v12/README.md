# v12 — Controls and diagnostics for the corrected protocol

## Goal

The dissertation reports the run of v11. In its own list of limits it named
three things that the run did not have (Sections 7.5 and 8.4 of the text of
22 November 2026):

1. no control for the quantum part of the variational classifier: no model
   without the entangling gates, and none with a random projection in place
   of the circuit;
2. no analysis without the samples taken under treatment;
3. the selected probes and the kernel matrices were not kept.

v12 adds them. It changes no file of v06–v11 and no number of the v11 run. It
uses v11's data, splits, seeds and training code, and every task checks that
it is on the splits of `v11/results/splits.json`.

**v12 was designed and run after the results of v11 were known.** Nothing in
it was pre-specified. The definitions of the control models and of the sample
set that is removed were fixed before any of them was run (`controls.py`,
`followup.py`).

## What runs

`launch.py` runs 160 single-threaded tasks; each writes
`results/parts/<task>.json`.

| Tasks | Number | What |
|---|---|---|
| `ctl:no_entangler:r{r}:k{k}` | 25 | The classifier without its ring of CNOT gates, on each split. Same 1,473 parameters and, from the same seed, the same initial values |
| `ctl:random_projection:r{r}:k{k}` | 25 | No circuit: 12 fixed random features `cos(w·x + b)` of the 16 inputs, then the classifier's head (897 trainable parameters) |
| `ctl:reference:r0:k0` | 1 | The unmodified classifier through v12's code path. It must give v11's scores on that split |
| `kernel:r{r}:k{k}`, `kernel:holdout` | 26 | The Gram matrix of the quantum kernel: entries and spectrum, next to the RBF kernel of the same split and to the quantum kernel of the same samples with the inputs in [0, π] (the interval of v06–v10) |
| `probes` | 1 | The 16 probes selected in each of the 25 splits and in the final training run, with the gene symbols of GPL6480 |
| `sens:r{r}:k{k}:{vqc,other,qk}` | 75 | v11's cross-validation task on the same split, with the follow-up biopsies removed from both sides |
| `sens:holdout:{neural:s{s},classical,qk}` | 7 | The same for v11's held-out run |

The two control models are trained by v09's `train_quantum_vqc`, the loop that
trains the classifier in v11; only the model that the loop builds is replaced.
The `sens` tasks call v11's `task_cv` and `task_holdout` with filtered indices.

**The follow-up biopsies.** The mycophenolate sub-series has 46 skin biopsies
taken at baseline (`SScMH_<patient>_base_<site>`) and 84 taken 6, 12 or 24
months later (`SScMH_<patient>_<months>mo_<site>`). The metadata mark 50 of
the 130 as treated, 20 of them baseline biopsies, and give no treatment field
for 54 of the follow-up biopsies. The 84 follow-up biopsies are therefore
the samples of this sub-series that can have been taken under treatment, on
the assumption that its baseline biopsies precede the treatment; v12 removes
all of them and keeps the baseline biopsies. The other sub-series record no
treatment at all, so the analysis cannot remove every treated sample. This
leaves 144 cases (69 in skin) and all 52 controls: 158 samples in the
training pool and 38 in the held-out set.

## Checks built into the tasks

- Every task: the held-out split equals the one of `v11/results/splits.json`.
- `ctl:reference:r0:k0`: AUC and all 45 scores identical to v11's.
- `ctl:no_entangler`: the length of each qubit's Bloch vector at the readout
  is measured on the trained model. Without the ring it must be 1 (the qubits
  are not entangled); it is between 0.999999 and 1.000001 in all 25 models.
- `kernel`: the matrix is computed from the state vectors of the feature map.
  300 entries per task are compared with v06's compute–uncompute circuit, and
  the support-vector machine of v11 is refitted on the matrix with the
  recorded C: its scores must be v11's stored scores.
- `probes`: the listed probes must give exactly the feature matrix that
  v11's `features()` returns for that split.
- `summarise.py`: every stored AUC of v11 is recomputed from its scores; the
  evaluation samples of each `sens` task are those of v11's split minus the
  follow-up biopsies.

## How to run

```powershell
# from GSE76809Examples\v12, after `conda activate jup`; v11\results must be there
python launch.py --out results --workers 26     # 76 minutes on a 20-core i7-13850HX
python summarise.py --out results               # statistics -> results/SUMMARY.md
python launch.py --out smoke --smoke            # 4-epoch test of every task type
```

A re-run skips finished tasks. `run_info.json`, `launch_log.txt`,
`code_snapshot/` and `pip_freeze.txt` record the run; the package list is
identical to the one of the v11 run. The per-task console logs are excluded
by `.gitignore`.

## Results (run of 22 November 2026)

`results/SUMMARY.md` has every table and `results/v12_results.json` every
number. 160 tasks, none failed. The statistics are those of v11's `merge.py`:
the corrected repeated-CV t-test on the 25 paired differences, then Holm.

**1. Control models** (25 splits; Holm over the two contrasts)

| Model | Mean AUC | SD | Difference from the classifier | 95% interval | p | Holm |
|---|---|---|---|---|---|---|
| Variational classifier (v11) | 0.7318 | 0.0882 | | | | |
| Without the entangling ring | 0.6797 | 0.1046 | −0.0521 | −0.140 to +0.035 | 0.2309 | 0.4619 |
| Random projection in place of the circuit | 0.7020 | 0.1030 | −0.0298 | −0.140 to +0.080 | 0.5815 | 0.5815 |

Neither difference is detectable. The minimum detectable effects are 0.09
and 0.11 at the nominal level (0.12 and 0.16 for 80% power), so the run
cannot show that the entangling gates or the circuit add to the performance,
and it cannot show that they add nothing. Without the ring the Bloch vectors
have length 1; in the classifier trained on split r0k0 they average 0.47.
Removing the entanglement restores the full length of the Bloch vectors and
takes the correlations between qubits out of the readout (v13, task
`readout`); the interval of the difference allows a loss of 0.14 as well as
a small gain, so the control shows neither a benefit nor a cost of the ring.

**2. Kernel matrices** (mean over the 25 training matrices)

| Quantity | Quantum kernel | Quantum kernel, inputs in [0, π] | RBF kernel |
|---|---|---|---|
| Median off-diagonal entry | 0.037 | 0.018 | 0.603 |
| Off-diagonal entries below 0.1 | 79.3% | 95.0% | 8.3% |
| Share of the trace in the largest eigenvalue | 9.5% | 4.2% | 62.5% |
| Participation ratio of the eigenvalues | 56.4 | 117.6 | 3.8 |

Two random six-qubit states have a mean fidelity of 1/64 = 0.016. With the
interval of the original protocol the matrix is close to the identity; with
the interval of v11 it is less so. The recomputed matrices agree with v06's
circuit to 15 decimal places on 7,800 entries, and they reproduce the stored
scores of all 26 kernel runs of v11 to 13 decimal places. No model was fitted
on the matrix with the inputs in [0, π].

**3. Selected probes**

66 different probes are selected in at least one of the 25 splits: 1 in all
25, 3 in 20 or more, 11 in 13 or more, 22 in one split only. Two splits share
7.8 of their 16 probes on average (3 to 14). `SUMMARY.md` lists the 16 probes
of the final training run; 14 have a gene symbol in the platform table. The
probes were not validated.

**4. Without the follow-up biopsies**

| Model | CV AUC, all samples (v11) | CV AUC, retrained without | CV AUC, v11's models re-scored without | Held-out, all | Held-out, retrained without |
|---|---|---|---|---|---|
| RBF SVM | 0.7484 | 0.6898 | 0.7272 | 0.7111 | 0.6094 |
| XGBoost | 0.7431 | 0.7194 | 0.7264 | 0.6869 | 0.5892 |
| VQC | 0.7318 | 0.6713 | 0.7331 | 0.6832 | 0.5774 |
| MLP | 0.7184 | 0.6985 | 0.6950 | 0.7552 | 0.5953 |
| L1 logistic regression | 0.6745 | 0.6906 | 0.6584 | 0.7172 | 0.5623 |
| Quantum kernel | 0.6688 | 0.5950 | 0.6555 | 0.5737 | 0.6532 |

None of the six comparisons of v11 is significant when the models are
retrained without the follow-up biopsies (p from 0.0723 to 0.7348; Holm from
0.4339 to 1) or when v11's models are re-scored without them (p from 0.2735
to 0.8975). With these samples or without them, no comparison is detectable;
the analysis cannot show more than that, and it does not show that the
treatment is without effect. Retrained,
the VQC is 0.019 to 0.048 below the SVM, the MLP and XGBoost, and every model
but the logistic regression scores lower than with all samples. The training
parts are 30% smaller (about 126 samples instead of about 179) and hold
fewer than half of the skin cases, so that fall cannot be separated from the
loss of data or from the change in the mix of tissues: the rule that knows
only the tissue of a sample falls from 0.572 to 0.502 on the same splits.
The held-out set keeps 38 samples (27 cases, 11 controls).

## Corrections of wording (22 November 2026, after a review)

Three sentences of this file were corrected; no code and no result changed.

- The control without the ring: the earlier text said that removing the
  entanglement "restores the full length of the readout and does not raise
  the AUC". The readout of the full classifier is not blind to correlations
  between qubits (v13), and the interval of the difference is wide.
- The follow-up biopsies were called "every sample that can have been taken
  under treatment". That holds for the mycophenolate sub-series, and only if
  its baseline biopsies precede the treatment.
- "The verdict of v11 does not depend on these samples" claimed more than
  the analysis can show.

`results/SUMMARY.md` is generated by `summarise.py` and was left as it was
run; its sentence on the follow-up biopsies has the earlier wording.

## Limits

- Post hoc: designed after the v11 results were known.
- The controls have the detection limit of v11, about 0.1 AUC.
- The `sens` tasks keep stages 3 to 6 of the preprocessing as in v11: fitted
  on all 280 samples, without the labels.
- The classifier was trained again on one split only, so the Bloch-vector
  length of the trained classifier (0.47) comes from one model.
- The kernel with the inputs in [0, π] was examined as a matrix; it was not
  evaluated as a classifier on the splits of v11.
- v14 repeated the control models and the analysis without the follow-up
  biopsies with every preprocessing stage fitted inside the inner splits. The
  two controls then lie +0.0014 and −0.0143 from the classifier (here −0.0521
  and −0.0298), again not detectably.
