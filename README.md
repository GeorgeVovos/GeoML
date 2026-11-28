# Quantum versus classical machine learning on gene-expression data

Code, results and text of the master's dissertation *Quantum versus classical
machine learning on gene-expression data: a controlled evaluation of a
variational quantum classifier and a fidelity quantum kernel in systemic
sclerosis* (Georgios Vovos and Nikolaos Vovos, University of Thessaly,
Department of Digital Systems, 2026).

The dissertation asks whether quantum machine-learning models classify real
gene-expression data better than well-tuned classical ones. The task is to
tell systemic sclerosis cases from controls in the public GEO dataset
GSE76809: 280 samples (228 cases, 52 controls) from 130 patients. The quantum
models have four and six qubits and run on a simulator.

No advantage was detected, in performance or in computing time. Defects of the
evaluation and the choice of statistical test moved the scores more than the
choice of model did.

[Code examples](#code-examples) ·
[Findings](#findings) ·
[Value of the dissertation](#value-of-the-dissertation) ·
[Limits](#limits) ·
[Repository layout](#repository-layout) ·
[Running the code](#running-the-code) ·
[Datasets](DATASETS.md)

## Code examples

All examples are in [`GSE76809Examples/`](GSE76809Examples), one folder per
version. A version changes one thing or asks one question, and it stays
runnable after a later one supersedes it, so a statement about what changed
between two versions can be checked. Each folder has a `README.md` with the
details and, if it was run, a `results/` folder.

The versions fall into three phases. The dissertation reports the third.

### 1. Exploration: v01 to v05

First comparisons, on 266 samples split per sample. Each version is scored
on one test set, and from v03 on by cross-validation as well. They are not
in the dissertation. They show how easily a quantum model looks good, and
how each result changed when a flaw of the version before it was fixed.

| Version | What it does | Why | What came out |
|---|---|---|---|
| [v01](GSE76809Examples/v01/README.md) | An eight-qubit, three-layer variational quantum classifier with angle encoding (465 parameters) against a plain neural network (17,345 parameters), on the 50 probes with the largest variance. One split into 212 training and 54 test samples; no class balancing and no early stopping | A first check of whether a small circuit can tell cases from controls at all, next to a network with little tuning | The network wins clearly (AUC 0.84 against 0.57). The quantum model finds one of the eight controls in the test set and takes 355 seconds to train, against 1.2 |
| [v02](GSE76809Examples/v02/README.md) | 100 probes chosen by mutual information with the label in place of 50 by variance; SMOTE oversampling and a class-weighted loss; a data re-uploading circuit, which loads the inputs again in every layer (eight qubits, three layers; 3,729 parameters, 72 of them in the circuit); a learning-rate schedule and early stopping; a larger network (139,169 parameters) | In v01 the quantum model ranked the samples near chance and found one of eight controls. One sample in seven is a control, and the circuit read each input once | The AUC of the quantum model goes from 0.57 to 0.88 and its accuracy is 87.0%. It now has the better accuracy and F1, and the network still ranks better (0.94). Early stopping picks the epoch on the test set that is then scored, a defect that stays in some form until v11 |
| [v03](GSE76809Examples/v03/README.md) | Amplitude encoding, which loads 64 features into six qubits, in a circuit with classical layers before and after it (4,361 parameters); more balancing and regularisation (BorderlineSMOTE, mixup, label smoothing); a tuned decision threshold; three-fold cross-validation; an ensemble of the two models | The circuit of v02 read one value per qubit, and the result rested on one split. To use more features and to check the result on more than one split | On the test set the quantum model has the best accuracy (96.3%) and an AUC of 0.913; the network has 0.951 and the ensemble 0.957. Cross-validation gives 0.9975 and 0.9909, which is leakage: the folds were drawn from the oversampled data, so synthetic copies of a sample lay on both sides of a fold |
| [v04](GSE76809Examples/v04/README.md) | Oversampling, feature selection and scaling are refitted inside each fold, and every model gets the same folds. A quantum-kernel support-vector machine (eight qubits) and XGBoost with fixed settings join; the classifier now measures in three bases (six qubits, six layers, 5,619 parameters). Five-fold cross-validation, learning curves at four training sizes, paired t-tests | To remove the leakage that v03 exposed, and to compare more than one quantum model with more than one classical model | The quantum classifier has the highest cross-validation AUC (0.983; network 0.975, XGBoost 0.920, quantum kernel 0.891) and beats XGBoost at p = 0.0147. On the test set the network leads (0.957 against 0.897). The test is an uncorrected t-test over five folds, which overstates significance, and no other version has a quantum model that beats XGBoost by a test |
| [v05](GSE76809Examples/v05/README.md) | The comparison of v04 with a leaner pipeline: class weights and no synthetic oversampling; 16 probes chosen by the ANOVA F-test in place of 64 by mutual information; a four-qubit classifier (1,405 parameters), a smaller network (26,577) and a six-qubit kernel; another split of the data | To see whether the result of v04 depends on the feature selection, the oversampling or the split | The result depends on them. Every model scores lower in cross-validation. The network leads (0.891) and beats the quantum classifier (0.832; p = 0.025), which ties with XGBoost (0.825; p = 0.87). The quantum kernel has 0.693 |

### 2. The original protocol: v06 to v10B

The pipeline that every later version reuses: 16 probes chosen by the ANOVA
F-test; a four-qubit data re-uploading classifier with 1,473 parameters; a
neural network of matching size (its "classical twin"); a six-qubit fidelity
quantum kernel on six principal components of those probes, with a
support-vector machine on the same input as its twin; and tuned classical
baselines. It still has 266 samples split per sample, so its scores are too
high (see v11). The dissertation quotes v06 to v09 as "the original
protocol", for comparison only.

| Version | What it does | Why | What came out |
|---|---|---|---|
| [v06](GSE76809Examples/v06/README.md) | The reference pipeline. XGBoost is tuned over 81 settings by an inner cross-validation; the network is cut to the size of the quantum classifier (1,617 against 1,473 parameters); the classifier loads all 16 features in each of its eight layers through learned weights; an L1 logistic regression joins. Five-fold cross-validation, a test set of 54 samples, learning curves at six training sizes, fixed seeds, the corrected resampled t-test and the Holm correction | v04 and v05 disagreed, and in both XGBoost ran with fixed settings and the network had about 20 times the parameters of the quantum classifier. The comparison needed a tuned classical baseline and a network of the same size as the quantum classifier | Tuned XGBoost leads (0.892 in cross-validation, 0.938 on the test set). The quantum classifier (0.803) is level with its twin (0.798) and the support-vector machine (0.812); the quantum kernel is last (0.570). No comparison is significant after the Holm correction |
| [v06B](GSE76809Examples/v06B/README.md) | Changes only the step that produces the 16 inputs: 64 probes reduced to 16 principal components, a supervised encoder network, or an unsupervised autoencoder, each fitted on the training part of a fold. Four models of v06 read each of the three | Selecting probes one at a time ignores the correlations between them. To see whether a learned representation serves the models better | The supervised encoder has the best mean AUC for every model (0.895 to 0.929, against 0.727 to 0.837). The gain is largest for the two models that scored lowest, the support-vector machine (0.202) and the quantum classifier (0.182), but none is significant after the Holm correction on five folds. The autoencoder adds little |
| [v07](GSE76809Examples/v07/README.md) | A driver that runs the cross-validation of v06 on several datasets and compares every model with the logistic regression. The models are unchanged | Everything so far rests on one dataset. To see whether the results of v06 hold beyond it | Only GSE76809 was run, and its per-fold values equal those of v06, so there is no new evidence. The label rules of the three other datasets are placeholders, and one of them, GSE9285, is a part of GSE76809. The question is open |
| [v08](GSE76809Examples/v08/README.md) | Sample efficiency: training sets with as many cases as controls, 10 and 20 per class; 20 random subsets of each size and three initialisations of the quantum classifier on each; the test set of v06 scores them. The quantum kernel is left out for its running time | Little data is where a quantum advantage is claimed most often, and the learning curve of v06 hinted at one. That curve mixed less data with fewer controls and had three repeats | No advantage appears. At 10 per class: network 0.722, logistic regression 0.705, XGBoost 0.682, quantum classifier 0.627. At 20: network 0.755, XGBoost 0.744, logistic regression 0.740, quantum classifier 0.697. Three classical models score above the classifier at both sizes |
| [v09](GSE76809Examples/v09/README.md) | Encoding ablation: the circuit, the data and the training of v06 are fixed and only the way the data are loaded changes: angle, dense angle, amplitude, IQP-type or data re-uploading, which is the model of v06 and the reference | Between v01 and v06 the features, the balancing, the encoding, the depth and the readout had all changed, so the gain could not be credited to the encoding | Re-uploading 0.803, IQP 0.787, dense angle 0.759, angle 0.756, amplitude 0.514. Only amplitude differs after the Holm correction (p = 0.042), and v11 does not reproduce its fall to chance (0.692 there). The other four lie within 0.05 AUC of one another. Larger gaps in an earlier run came from inputs that were not bounded |
| [v09C](GSE76809Examples/v09C/README.md) | Keeps re-uploading and adds each fixed encoding of v09 on top of it in every layer | To see whether encodings add up: a fixed encoding and the learned re-uploading might carry different information | Every combination scores lower than re-uploading alone (0.812): IQP 0.658, amplitude 0.587, angle 0.539, dense angle 0.431. The run predates the bounding of the inputs, so part of the loss is that scaling artefact |
| [v10A](GSE76809Examples/v10A/README.md), [v10B](GSE76809Examples/v10B/README.md) | The experiments of v08 (v10A) and v09 (v10B) on a density-matrix simulator, with a depolarising channel after every gate at five noise levels and 40 training epochs in place of 80 | Every other version of this phase simulates without noise, and little data and the encoding were the two questions most worth asking under noise | The code was not run. As written, v10A asks for 50 samples per class where the pool has 30 controls, and v10B lacks the bounding of the inputs that v09 has. v14 simulates noise for the reported experiment |

### 3. The corrected protocol: v11 to v14

A review of the code found defects of the evaluation that rewording the text
could not fix. v11 runs the same models with the defects corrected; it is the
experiment that the dissertation reports (Chapter 6). v12, v13 and v14 are
additional analyses (Appendix C). They were designed after the results of v11
were known, they say so, and they change no number of v11.

| Version | What it does | Why | What came out |
|---|---|---|---|
| [v11](GSE76809Examples/v11/README.md) | The reported experiment. The models of v06 and v09 on corrected data and splits: 280 samples with 52 controls; every split by patient; five-fold cross-validation repeated five times and tested with the corrected repeated-CV t-test; a held-out fifth of the patients (56 samples); early stopping on an inner split; the quantum kernel tuned like its twin. It also repeats the learning curve, the experiment of v08 and the encoding ablation, to which it adds a two-by-two design (projection learned or frozen, loaded in every layer or once). 346 tasks, 7 hours | The original protocol had patients on both sides of its splits (37 of its 54 test samples shared a patient with the training set), missed 14 controls, all 12 from blood among them, and let the scored data choose the stopping epoch. The defects were in the code, so rewording the text could not fix them | Every model but the quantum kernel loses 0.06 to 0.16 AUC (XGBoost from 0.892 to 0.743, the quantum classifier from 0.803 to 0.732); the kernel gains 0.10. The four best lie within 0.03, the lead of XGBoost over the classifier shrinks from 0.089 to 0.011, and no comparison is detectable. The five encodings lie within 0.087, there is no advantage with 10 or 20 samples per class, and in the oesophagus every model is near chance |
| [v12](GSE76809Examples/v12/README.md) | 160 new tasks on the data, splits and seeds of v11: the classifier without its entangling gates; 12 fixed random features in place of the circuit; the kernel matrices and the probes selected in each split, which v11 had not kept; the experiment again without 84 follow-up biopsies of a treatment study | The dissertation itself named what v11 lacked: a test of whether the quantum part contributes, an analysis without the samples that may have been taken under treatment, and a look at the selected probes and the kernel | The two controls score 0.6797 and 0.7020 against 0.7318 for the classifier, 0.0521 and 0.0298 below it (p = 0.23 and 0.58): not detectable in a design that would detect about 0.12 and 0.16. The question stays open. The quantum kernel matrix is close to the identity (median off-diagonal entry 0.037, against 0.603 for the RBF kernel). 66 different probes are selected over the 25 splits, one of them in all 25. Without the follow-up biopsies no comparison is significant |
| [v13](GSE76809Examples/v13/README.md) | Fits the probe selection, the scaling and the PCA inside the inner splits, with the model code unchanged; resamples patients instead of samples for the held-out intervals; computes the kernel from state vectors and runs the classifier one circuit per batch; derives what the readout measures. 86 tasks, 44 minutes | A review of the thesis made four points that needed a computation: the 16 probes were selected before the inner splits that tune and stop the models; the held-out intervals ignored that samples cluster within patients; the cost belonged to one implementation; and the thesis had argued that the readout is blind to correlations between qubits | The inner estimates of v11 were 0.08 to 0.12 AUC too high, but on the evaluation folds no model changes detectably. The quantum classifier goes from 0.7318 to 0.7096 and is now 0.0099 below its twin. The held-out intervals widen by 0.05 to 0.13. The kernel takes 5.3 seconds instead of 2,457, about 30 times its twin instead of 6,800; an epoch of the classifier takes 0.47 seconds instead of 9.63, about 50 times its twin. Each readout equals a product of Pauli operators on two to four qubits, so it does see correlations |
| [v14](GSE76809Examples/v14/README.md) | Moves the first preprocessing stages as well (complete probes, log transform, quantile normalisation, variance filter) inside the splits, in two runs; repeats that way the ablation, the learning curve, the experiment of v08, the controls and the analysis without follow-up biopsies; compares the models in pairs on the held-out set; times the kernel with each state prepared once; simulates both quantum models with depolarising gates, readout errors and a finite number of shots. 620 tasks, 7.6 hours | A second review named statements that said more than had been measured. Five of them could be measured | No model changes detectably, though the runs resolve a change only to about 0.10 to 0.19 AUC. The quantum classifier scores lower in each stricter run (0.7318, 0.7096, 0.6919, 0.6869) and ends fifth of six, 0.0265 below its twin. No comparison is detectable after both corrections, and on the held-out set none of the six paired intervals excludes zero. The range of the encodings shrinks to 0.0506, and the two controls lie 0.0014 above and 0.0143 below the classifier. The kernel takes 3.1 seconds, about 18 times its twin. With 1,000 shots or more the classifier stays within 0.011 AUC under noise; the kernel loses 0.147 at the strongest noise with 1,000 shots |

[`shared/`](GSE76809Examples/shared) holds what several versions use: the
seeding (`seed_utils.py`), the statistical tests (`stats_utils.py`: the
corrected resampled t-test, the Holm correction, McNemar's test and effect
sizes), the subsampling (`subsampling.py`) and the L1 logistic regression
(`model_classical_logreg.py`).

## Findings

Scores of the reported run (v11): mean AUC over 25 splits by patient, and AUC
on a held-out fifth of the patients.

| Model | Cross-validation | Held-out set |
|---|---|---|
| Support-vector machine | 0.7484 | 0.7111 |
| Gradient-boosted trees (XGBoost) | 0.7431 | 0.6869 |
| **Variational quantum classifier** | 0.7318 | 0.6832 |
| Neural network, the classical twin of the classifier | 0.7184 | 0.7552 |
| Logistic regression | 0.6745 | 0.7172 |
| **Fidelity quantum kernel** | 0.6688 | 0.5737 |

1. No advantage in performance was detected. None of the six planned
   comparisons survives the correction for the overlap between training sets,
   with or without the correction for multiple comparisons. The quantum
   classifier is 0.0134 above its classical twin (p = 0.76) and 0.0113 and
   0.0166 below the trees and the support-vector machine. The quantum kernel
   is 0.0796 below the support-vector machine on the same input.
2. A difference that was not detected may still exist. The difference between
   the classifier and its twin that the design would detect with 80% power is
   estimated at about 0.13 AUC. The corrected test has a floor that more
   repetitions of the cross-validation cannot lower; more samples, above all
   more controls, can.
3. The encoding made no detectable difference. Five ways of loading the data
   into the same circuit lie within 0.0867 AUC, less than one standard
   deviation of the reference. Neither learning the projection nor loading it
   in every layer has a detectable effect, and neither do two controls: the
   classifier without its entangling gates, and a random projection in place
   of the circuit. The experiments cannot say that the quantum part
   contributes, or that it does not.
4. The simulated quantum models were slower. As first implemented, the
   classifier takes about 860 times and the kernel about 6,800 times the time
   of its classical twin. Faster implementations bring this down to about 50
   times per epoch and about 18 times. The size of the gap depends on the
   implementation, but the quantum models are slower in every case.
5. The number of significant comparisons depends on the analysis. The same 125
   per-split scores give three, one or no significant comparisons, depending
   on whether the test corrects for dependence and for multiple comparisons.
   By the uncorrected test the quantum classifier beats the logistic
   regression at p = 0.0001; with both corrections p = 0.80.
6. The evaluation moved the scores more than the models did. Keeping every
   patient on one side of a split, restoring 14 missing controls and taking
   the early stopping off the scored data lowered the classical models by 0.06
   to 0.16 AUC and the quantum classifier by 0.07. A lead of the trees over
   the quantum classifier of 0.0894 shrank to 0.0113.
7. A stricter evaluation does not help the quantum classifier. Three later
   runs fit more of the preprocessing inside the splits. No model changes
   detectably, but the classifier goes from 0.7318 to 0.7096, 0.6919 and
   0.6869, and in the strictest run it is fifth of the six models, 0.0265
   below its twin. The reported run is the most favourable of the four to it.
8. There is no sign of an advantage with little data, and simulated noise does
   not change the conclusion. With 10 or 20 samples per class the classifier
   does not beat its twin. Under a simple noise model (depolarising gates,
   readout errors, a finite number of shots) it stays within 0.011 AUC of its
   score with 1,000 shots or more; the kernel loses 0.1469 at the strongest
   noise with 1,000 shots.

At this scale the experiments did not demonstrate a quantum advantage. They do
not show that one is impossible.

## Value of the dissertation

The dissertation found no quantum advantage. Its contribution is the method,
most of which can be reused in other comparisons of quantum and classical
models.

- The comparison could have come out either way. It applies together a control
  for each of six weaknesses that recur in published comparisons of quantum
  and classical models on biomedical data: leakage through preprocessing and
  resampling, weak classical baselines, unequal model sizes, tests that ignore
  the dependence between folds, no correction for multiple comparisons, and no
  statement of what could have been detected. None of the five empirical
  studies that the dissertation reviews applies all six.
- Two of its results hold beyond this dataset. The number of significant
  comparisons depends on the analysis (finding 5). The corrected test also has
  a floor: on one dataset, repeating the cross-validation cannot bring the
  detectable difference below 0.98 standard deviations of the per-split
  differences, and five repetitions are already within 13% of that. What
  lowers it is more samples, above all more controls, rather than more folds
  or another architecture.
- It publishes a register of 18 defects of its own evaluation, runs the whole
  experiment again with 8 of them corrected and reports what they had cost
  (finding 6).
- The encoding ablation, its two-by-two design and the two control models ask
  whether the quantum circuit adds anything that a classical layer does not.
  In the classifier, 95.7% of the parameters are classical.
- It states a fairness protocol of six commitments, each tied to a file or a
  result in this repository, and assesses itself against them. Every split,
  the score of every model on every split, the code as it ran and the package
  versions are stored with the results, and the later versions check
  themselves against the earlier ones.

## Limits

- There is one dataset, and it is small: 280 samples, 52 of them controls. The
  design detects differences of about 0.1 AUC and says nothing about smaller
  ones.
- The quantum models are simulated at small scale, with four and six qubits
  and without noise in the reported run. Nothing follows for larger circuits,
  larger data or real devices.
- The classical baselines were tuned and the quantum classifier was not. The
  models are not given the tissue, and in the oesophagus no model does much
  better than chance.
- v12, v13 and v14 are post hoc: they were designed with the earlier results
  known.
- Which run to report is an open choice. The reported run (v11) fits part of
  the preprocessing outside the splits, and the stricter runs are reported as
  additional analyses. The conclusion is the same in all of them, but see
  finding 7.

Section 7.4 of the dissertation states these and others.

## Repository layout

| Path | What it holds |
|---|---|
| [`GSE76809Examples/`](GSE76809Examples) | The code examples `v01` to `v14` and `shared/`, with their results |
| [`thesis/11-03-2026-EN/`](thesis/11-03-2026-EN) | The dissertation (`.docx`, in English, with the comments of the supervisor and the replies) and `figures/make_figures.py` |
| [`DATASETS.md`](DATASETS.md) | Systemic sclerosis datasets in GEO, and how to search and download them |
| `download_geo.py`, `search_geo.py` | Download and search GEO |
| `data/` | The downloaded data; not in the repository |

## Running the code

The results are in the repository, so nothing has to be run to read them.
Start with `results/SUMMARY.md` in `v11` to `v14`.

To run an experiment:

```powershell
# Python 3.12 with PennyLane 0.45.1, PyTorch, scikit-learn 1.9.1, XGBoost and
# imbalanced-learn. The exact versions are in
# GSE76809Examples/v11/results/pip_freeze.txt
pip install -r requirements.txt              # what the download scripts need
python download_geo.py --gse GSE76809        # writes data/GSE76809/

cd GSE76809Examples\v11
python launch.py --out smoke --smoke                 # short test of every task type
python launch.py --out results_rerun --workers 14    # the full run: about 7 hours
python merge.py --out results_rerun                  # statistics -> SUMMARY.md
```

- A task whose result file exists is skipped. `--out results` therefore runs
  nothing, because the results are there; give another folder, as above.
- `v12`, `v13` and `v14` run the same way, with `summarise.py` in the place
  of `merge.py`. They read the stored results of the versions before them.
- For `v01` to `v09C` the command is in the README of the folder.
- The splits depend on the version of scikit-learn.
- On Windows, activate the environment first (`conda activate <name>`).
  Calling its `python.exe` directly can crash on the first import.

## More to read

- [GSE76809Examples/README.md](GSE76809Examples/README.md): a longer summary
  of every version, v01 to v14: why it was made, what it changed and how its
  result compares with the versions before it.
- [DATASETS.md](DATASETS.md): other systemic sclerosis datasets in GEO.
