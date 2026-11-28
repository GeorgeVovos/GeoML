# v14 — What a second review left open

## Goal

A second review of the thesis (November 2026) named statements that were
stronger than the evidence. The text of the thesis was weakened accordingly.
Five of them can be measured, and v14 measures them:

1. **Stages 3 to 6.** The pipeline drops probes with a missing value, shifts
   and log-transforms the values, maps every probe to a normal distribution by
   its quantiles and keeps the half of the probes with the larger variance.
   v11 fits these four stages once, on all 280 samples, so they read the
   samples on which the models are scored (not their labels). The thesis
   called the effect mild and neutral for the comparison without having
   measured it.
2. **Held-out set.** The arms were not compared on the held-out set by a
   paired method.
3. **The other experiments.** v13 nested stages 8 to 11 for the main
   experiment only. The encoding ablation, the two control models, the run
   without the follow-up biopsies, the learning curve and the
   sample-efficiency sweep still tuned or stopped their models on features
   that the inner validation samples had helped to choose.
4. **Kernel cost.** v13 timed a state-vector kernel that prepares the
   training states twice (504 preparations for 280 samples).
5. **Noise.** Both quantum models are simulated without noise and with exact
   expectation values. The thesis expects this to favour them and had not
   measured by how much.

v14 changes no file of v06–v13 and no number of the v11 run. It uses v11's
data, splits, seeds and model code, and every task checks that it is on the
splits of `v11/results/splits.json`.

**v14 was designed and run after the results of v11, v12 and v13 were
known.** Nothing in it was pre-specified. It is an additional analysis: the
thesis keeps the numbers of v11 and reports v14 in Appendix C.

## What runs

`launch.py` runs 620 single-threaded tasks; each writes
`results/parts/<task>.json`.

| Tasks | Number | What |
|---|---|---|
| `prepare`, `check:stages`, `check:noise`, `cost:kernel` | 4 | Cache of the values before stage 3; checks (below); the kernel arm timed with the training states prepared twice and once. Run first, one after the other |
| `outer:…` | 82 | v11's main experiment (75 cross-validation tasks, 7 of the held-out run) with stages 3 to 6 fitted on the training part of the split; everything else as in v11 |
| `full:…` | 82 | The same with every stage, 3 to 6 and 8 to 11, fitted inside the inner splits as well |
| `abl:{encoding}:r{r}:k{k}` | 176 | v11's encoding ablation (seven encodings on 25 splits, the reference on one as a check), stages as in `full` |
| `ctl:{name}:r{r}:k{k}` | 50 | v12's two control models, stages as in `full` |
| `sens:…` | 82 | v12's run without the 84 follow-up biopsies, stages as in `full` |
| `curve:f{i}:p{p}:{vqc,other,qk}` | 48 | v11's learning curve, stages as in `full` |
| `eff:n{n}:s{s}` | 40 | v11's sample-efficiency sweep, stages as in `full` |
| `noise:qk:…`, `noise:vqc:…` | 56 | The kernel and the classifier of the reported run with gate noise, readout errors and shots (25 splits and the final training run each; five seeds for the classifier) |

**Stages 3 to 6 on a part of the samples** (`stages.py`, `GlobalStages`).
The code is that of `data_v11._load_from_csv`, written as a transformer that
is fitted on some rows and applied to others. Fitted on all rows it returns
the matrix of v11 exactly. Two things have to be decided for a row that was
not in the fit, and both use the fitted rows alone:

- A probe is kept if it has no missing value in the fitted rows. Another row
  can have one; it then takes the median of the probe in the fitted rows.
- The shift of stage 4 is the smallest value of the fitted rows. A smaller
  value of another row is raised to it, so that the logarithm exists; the
  quantile transformation maps such a value to its lower bound in any case.

**`outer` and `full`.** In `outer` the four stages are fitted on the training
part of a split and applied to its evaluation part; from there on the code of
v11 runs unchanged, so the inner validation and the inner early-stopping
split still work on features of the whole training part. In `full` they do
not:

- *Tuned models* (XGBoost, RBF SVM, logistic regression, quantum kernel).
  Each candidate setting is scored on the three inner folds, with stages 3 to
  6 and 8 to 11 fitted on the inner training part alone. The chosen setting
  is then fitted on the features of the whole training part.
- *Neural models* (classifier, twin, encoding variants, control models). The
  inner split is drawn first, with v11's seed, and every stage is fitted on
  its fitting part. Where v11 trains without early stopping (learning curve,
  sample efficiency) the stages are fitted on the whole training subset.

The search is a stand-in for `GridSearchCV` inside the model functions of
v06, as in v13 (`stages.Search`); the model functions are called as they are.

**The held-out comparison** is computed in `summarise.py` from the stored
scores of v11: 2,000 resamples of patients within their class (the resamples
of v13), the AUC of both arms on the same resample, for the two neural models
the mean over the five seeds.

**The noise** (`noise.py`) has one strength p: a two-qubit depolarising
channel with probability p after every CNOT, a one-qubit one with probability
p / 10 after every one-qubit gate, and every measured bit flipped with
probability p. p is 0, 0.001, 0.003, 0.01 and 0.03; expectation values and
kernel entries are exact or the mean of 10,000, 1,000 or 100 simulated
measurements. The model has no idle errors, no crosstalk and no coherent
errors, and connects every qubit with every other. It is not the model of a
device.

- *Kernel.* An entry is the probability of reading 0…0 after U(x) and the
  inverse of U(x'). With this noise it equals Tr(σ(x') ρ(x)), where ρ(x) is
  the state that the noisy U(x) prepares and σ(x') the readout operator
  carried back through the noisy inverse circuit. Two density matrices per
  sample therefore give every entry. Matrices, tuning of C and fit are those
  of v11.
- *Classifier.* Its circuit is simulated as a density matrix in torch and
  trained by v06's loop. It is trained without noise and run with noise, and
  trained with the noise in place. Training always uses exact expectation
  values: the cost of estimating gradients from shots is not simulated.

## Checks built into the tasks

- Every task: the held-out split equals the one of `v11/results/splits.json`.
- `check:stages`: `GlobalStages` fitted on all 280 samples returns the matrix
  and the probes of v11 without any difference; the search of v14, restricted
  to stages 8 to 11, returns the settings, the inner scores and the scores
  that v13 stored for the four tuned models on two splits; the neural path of
  v14 with stages 3 to 6 fitted on all samples returns the scores that v13
  stored for the twin network; the kernel with every state prepared once
  equals the kernel of v13.
- `check:noise`: without noise the kernel simulator equals v13's state-vector
  kernel (1e-15) and the classifier simulator equals v06's circuit (1e-15);
  with p = 0.01 the kernel entries equal the compute-uncompute circuit on
  PennyLane's `default.mixed` (4e-13) and the 12 readouts of the classifier
  equal three `default.mixed` circuits, one per basis (5e-13).
- `noise:qk`: without noise and with exact entries the arm returns v11's C
  and scores on every split (1e-9).
- `noise:vqc`: trained without noise through the density-matrix simulation,
  the classifier returns the AUC of v11 on all 25 splits to six decimals.
- `cost:kernel`: both variants return v11's C, AUC and held-out scores.
- `summarise.py`: the patient resamples reproduce the intervals of v13; the
  reference encoding of the ablation, trained through v09's model on one
  split, equals the classifier of `full` on that split.

## How to run

```powershell
# from GSE76809Examples\v14, after `conda activate jup`; v11, v12 and v13 results must be there
python launch.py --out results --workers 26     # 7.6 hours on a 20-core i7-13850HX
python summarise.py --out results               # statistics -> results/SUMMARY.md
python launch.py --out smoke --smoke            # 4-epoch test of every task type
```

A re-run skips finished tasks. `run_info.json`, `launch_log.txt`,
`code_snapshot/` and `pip_freeze.txt` record the run. The per-task console
logs and the cache of the values before stage 3 (24 MB, derived from
`data/`) are excluded by `.gitignore`.

## Results (run of 22 and 23 November 2026)

620 tasks, none failed, in one launch: 7 h 38 min with 26 workers (22 November
21:41 to 23 November 05:19). All tables are in `results/SUMMARY.md` and every
number in `results/v14_results.json`. The numbers of v11 are unchanged.

### 1. Stages 3 to 6 inside the splits

Mean AUC of the 25 splits (held-out AUC in brackets; neural models: mean of
five seeds).

| Model | Reported (v11) | Stages 8–11 nested (v13) | Stages 3–6 in the split (`outer`) | Every stage nested (`full`) |
|---|---|---|---|---|
| Variational quantum classifier | 0.7318 (0.6832) | 0.7096 (0.6525) | 0.6919 (0.6598) | 0.6869 (0.6554) |
| Quantum kernel | 0.6688 (0.5737) | 0.6763 (0.5879) | 0.6427 (0.6707) | 0.6576 (0.6747) |
| Neural network (twin of the classifier) | 0.7184 (0.7552) | 0.7195 (0.6574) | 0.7203 (0.7822) | 0.7134 (0.6545) |
| RBF support-vector machine | 0.7484 (0.7111) | 0.7591 (0.6929) | 0.7049 (0.6626) | 0.7264 (0.7980) |
| XGBoost | 0.7431 (0.6869) | 0.7400 (0.7071) | 0.7504 (0.7293) | 0.7449 (0.7475) |
| Logistic regression | 0.6745 (0.7172) | 0.6622 (0.7333) | 0.6885 (0.7414) | 0.6948 (0.7152) |

- **No model changes detectably.** Against v11 the means change by -0.0434
  (support-vector machine) to +0.0140 (logistic regression) in `outer` and by
  -0.0449 (quantum classifier) to +0.0203 (logistic regression) in `full`;
  every p is 0.47 or more.
- **The run cannot see a small effect.** The 95% intervals of these changes
  have half-widths of 0.10 to 0.19, and one split changes by -0.375 to
  +0.543, because the selected probes change: of the 16, 8.0 on average (5 to
  11) are those of v11 on the same split. The run shows no uniform inflation
  and cannot exclude an effect of several hundredths in either direction.
- **The quantum classifier is lower in all three stricter runs**: -0.0222
  (v13), -0.0398 (`outer`), -0.0449 (`full`), none detectable. Its twin stays
  within 0.005. In `full` the classifier is fifth of the six models, 0.0265
  below its twin and 0.0580 below XGBoost; in v11 it is third, 0.0134 above
  its twin. The reported run is the most favourable of the four to it.
- **The six comparisons.** `outer`: quantum kernel − XGBoost -0.1078,
  corrected p = 0.0418, the only corrected p below 0.05 in the four runs, and
  0.2507 after Holm. `full`: the smallest corrected p is 0.0709 (0.4256 after
  Holm). By the uncorrected test four (`outer`) and three (`full`) of the six
  are below 0.05; v11 has three. No comparison changes detectably against
  v11 (p of 0.52 or more).
- In `full` the inner estimates of the four tuned models lie 0.016 to 0.038
  below their scores on the evaluation folds.
- The rule for a missing value is hardly used: 21 of the 17,920 values of the
  selected probes in the evaluation folds.
- Fitted on a training part, stage 3 keeps 10,032 probes on average (9,667 to
  11,166; 8,907 on all samples) and stage 6 keeps 5,016 (v11: 4,453); 2,891
  are kept in both.

### 2. Paired comparison on the held-out set

Scores of v11 on the 56 held-out samples of 25 patients (7 of them controls),
2,000 resamples of patients within their class.

| Pair | Difference in AUC | 95% interval | Bootstrap p | Holm (6) |
|---|---|---|---|---|
| Quantum kernel − XGBoost | -0.1131 | -0.259 to +0.060 | 0.1720 | 0.6880 |
| Quantum kernel − RBF SVM | -0.1374 | -0.295 to +0.005 | 0.0540 | 0.3240 |
| VQC − Quantum kernel | +0.1095 | -0.021 to +0.229 | 0.1050 | 0.5250 |
| VQC − XGBoost | -0.0036 | -0.085 to +0.122 | 0.8720 | 1.0000 |
| VQC − MLP | -0.0719 | -0.202 to +0.036 | 0.2310 | 0.6930 |
| VQC − RBF SVM | -0.0279 | -0.176 to +0.107 | 0.7530 | 1.0000 |

None of the six intervals excludes zero. Of the nine other pairs two do, both
for the quantum kernel (against the neural network, -0.1814, and against the
logistic regression, -0.1434); they were not pre-specified and are not
corrected for 15 pairs. The two models with the highest held-out AUC, the
neural network and the support-vector machine, differ by +0.0440 (-0.052 to
+0.140). The held-out set supports no statement about the order of the arms.

### 3. The other experiments with every stage inside the inner splits

- **Encoding ablation.** Reference (learned re-uploading) 0.6869; dense angle
  0.6702, amplitude 0.7031, IQP-type 0.7208, angle 0.7084. The range is
  0.0506, 0.35 standard deviations of the reference (v11: 0.0867 and 0.98).
  No contrast is detectable (corrected p 0.6750 to 0.8522, 1.0000 after
  Holm). The reference, first of the five in v11, is now fourth. Two-by-two
  design: learned against frozen projection +0.0605 (p = 0.1391), every layer
  against once -0.0063 (p = 0.8864), interaction -0.0073 (p = 0.9299).
- **Control models.** Without the entangling gates 0.6883, +0.0014 from the
  reference (p = 0.9719; v12: -0.0521). Random projection in place of the
  circuit 0.6726, -0.0143 (p = 0.8407; v12: -0.0298). Not detectable in
  either setting; the first has changed its sign.
- **Without the 84 follow-up biopsies.** Mean AUC from 0.6054 (quantum
  kernel) to 0.7329 (XGBoost); the quantum classifier 0.6740, fifth, 0.0042
  below its twin. Corrected p 0.1470 to 0.9383; 0.8819 or more after Holm.
- **Learning curve** (three subsets per size). The quantum classifier is
  below its twin at five of the six sizes, as in v11; on the full pool 0.716
  against 0.838.
- **Sample efficiency** (20 subsets per size). 10 per class: classifier 0.559,
  twin 0.585, the twin ahead on 13 of 20 subsets, Wilcoxon p = 0.2943. 20 per
  class: 0.540 against 0.572, 16 of 20, p = 0.0172 (v11: 13 of 20). The p is
  not corrected for the two sizes, and the subsets overlap and share one test
  set.

### 4. The kernel arm with every state prepared once

| Implementation | State preparations | The two matrices | The whole arm | Over the classical twin (0.17 s) |
|---|---|---|---|---|
| Training states prepared for each matrix (v13) | 504 | 5.49 s | 5.60 s | about 32 times |
| Every state prepared once | 280 | 2.98 s | 3.07 s | about 18 times |

Both return the C, the AUC and the held-out scores of v11 (2,457 s there).

### 5. Gate noise, readout errors and shots

Quantum kernel, mean AUC of the 25 splits:

| p | Mean diagonal entry | Exact | 10,000 shots | 1,000 shots | 100 shots |
|---|---|---|---|---|---|
| 0 | 1.0000 | 0.6688 | 0.6696 | 0.6660 | 0.6533 |
| 0.001 | 0.8242 | 0.6706 | 0.6639 | 0.6623 | 0.6509 |
| 0.003 | 0.5614 | 0.6723 | 0.6751 | 0.6653 | 0.6489 |
| 0.01 | 0.1549 | 0.6626 | 0.6600 | 0.6433 | 0.5954 |
| 0.03 | 0.0189 | 0.6587 | 0.5763 | 0.5219 | 0.5143 |

The noise contracts the matrix (the diagonal falls towards the 1/64 of a
fully mixed state). With exact entries the AUC hardly moves. With shots the
contracted entries sink into the sampling error: at p = 0.03 the arm loses
0.0925 with 10,000 shots, 0.1469 with 1,000 (95% interval -0.291 to -0.002)
and 0.1544 with 100 (-0.302 to -0.007). At p = 0.01 it loses 0.0255 and
0.0734 with 1,000 and 100 shots, neither detectably.

Variational classifier, mean AUC of the 25 splits (v11: 0.7318; the
density-matrix simulation without noise returns it on all 25 splits to six
decimals):

| Training | p when run | Exact | 10,000 shots | 1,000 shots | 100 shots |
|---|---|---|---|---|---|
| Without noise | 0 | 0.7318 | 0.7318 | 0.7315 | 0.7265 |
| Without noise | 0.001 | 0.7322 | 0.7320 | 0.7312 | 0.7257 |
| Without noise | 0.003 | 0.7324 | 0.7321 | 0.7309 | 0.7267 |
| Without noise | 0.01 | 0.7313 | 0.7314 | 0.7297 | 0.7180 |
| Without noise | 0.03 | 0.7298 | 0.7291 | 0.7210 | 0.6903 |
| With the noise in place | 0.001 | 0.7333 | 0.7336 | 0.7329 | 0.7300 |
| With the noise in place | 0.003 | 0.7301 | 0.7302 | 0.7298 | 0.7229 |
| With the noise in place | 0.01 | 0.7378 | 0.7378 | 0.7367 | 0.7263 |
| With the noise in place | 0.03 | 0.7280 | 0.7271 | 0.7246 | 0.6976 |

With exact values or 1,000 shots or more no cell differs from 0.7318 by more
than 0.011. One loss is detectable: trained without noise and run at p = 0.03
with 100 shots, -0.0415 (95% interval -0.068 to -0.015).

## What the thesis does with it

The thesis reports v14 in five sections of Appendix C, with Tables 41 to 46,
and quotes the results where the chapters made the statements that the review
questioned. It keeps v11 as the reported run and v14 as an additional
analysis.

## Limits

- **Post hoc.** v14 was designed with the results of v11, v12 and v13 known,
  and it computes many numbers. The one corrected p below 0.05 (0.0418) and
  the Wilcoxon p of 0.0172 have to be read against that.
- **Resolution.** A change between two protocols is resolved to about 0.10 to
  0.19 AUC. "Not detectable" is not "no effect": the runs cannot say whether
  the global stages favoured one arm over another by a few hundredths.
- **Which run is the main one.** The reported run is the one of the four in
  which the quantum classifier scores highest and the only one in which it
  is above its twin. The conclusion of the thesis (no detectable advantage)
  is the same in all four, but a reader may ask why the strictest run is not
  the reported one. This is a decision of the author.
- **The two rules of `GlobalStages`** (median for a missing value, floor for
  a value below the fitted minimum) are choices of v14. They touch 21 of
  17,920 values.
- **More than the leak changes.** Fitted on a part of the samples, stage 3
  keeps more probes (10,032 against 8,907), so `outer` and `full` differ from
  v11 by the candidate probes as well as by what the stages have seen.
- **Noise.** One noise model with illustrative strengths: no idle errors, no
  crosstalk, no coherent errors, every qubit connected with every other. A
  device without full connectivity needs more than the 180 CNOT gates per
  kernel entry. The classifier is trained with exact expectation values;
  training with gradients estimated from shots is not simulated.
- **Held-out set.** 25 patients, seven of them controls; the bootstrap holds
  the trained models fixed.
- **Timings.** One machine, five measurements each, the final training run
  only.
- **Unchanged from v11.** The quantum classifier is not tuned, and the models
  have no tissue term.
