# Code examples on GSE76809: quantum and classical classifiers

This folder holds the code examples of the dissertation, v01 to v14. All of
them classify systemic sclerosis (SSc) cases against controls in the
gene-expression dataset GSE76809 (platform GPL6480), and compare quantum
models (variational quantum classifiers, quantum kernels) with classical
ones (neural networks, XGBoost, support-vector machines, logistic
regression). Below, VQC stands for the variational quantum classifier, MLP
for the neural network, SVM for the support-vector machine and CV for
cross-validation.

Each `vNN/` folder changes one thing or asks one question, stays runnable
after a later version supersedes it, and has its own `README.md`. This page
describes for each version why it was made, what it changed from the version
before it, what came out, and how that compares with the earlier results.
The [main README](../README.md) has a shorter version and the findings of
the dissertation.

| Phase | Versions | Data | Role |
|---|---|---|---|
| Exploration | v01 to v05 | 266 samples, split per sample | Not in the dissertation |
| Original protocol | v06 to v10B | 266 samples, split per sample | v06 to v09 are quoted in the dissertation, for comparison only |
| Corrected protocol | v11 to v14 | 280 samples, split by patient | v11 is the reported experiment; v12 to v14 are additional analyses |

Across v01 to v14 no quantum advantage was detected on GSE76809. The
versions that seemed to show one did so through the evaluation: leakage in
v03 and an uncorrected test in v04. With tuned baselines (v06) XGBoost led.
With the evaluation corrected (v11) the four best models lie within 0.03 AUC
of one another and no comparison is detectable, and with stricter
preprocessing (v13, v14) the quantum classifier scores lower still. The
simulated quantum models are slower wherever times were recorded.

## Overview

| Version | Why it was made | Main result |
|---|---|---|
| v01 | A first comparison with little tuning | The MLP wins clearly (AUC 0.84 against 0.57) |
| v02 | The quantum model of v01 ranked near chance and found one control in eight | The quantum AUC rises from 0.57 to 0.88; it has the better accuracy and F1, the MLP the better AUC (0.94) |
| v03 | To load more features per qubit and to test on more than one split | The quantum model has the best holdout accuracy; the CV scores close to 1 were leakage |
| v04 | To remove the leakage of v03; adds a quantum kernel and XGBoost | The VQC has the highest CV AUC (0.983) and beats XGBoost by an uncorrected test |
| v05 | To see whether the result of v04 depends on the pipeline | The result changes: the MLP leads (0.891) and the VQC (0.832) ties with XGBoost (0.825) |
| v06 | v04 and v05 disagreed, and neither had a tuned baseline or a size-matched network | Tuned XGBoost wins (0.892); the VQC (0.803) is level with the matched MLP and the SVM |
| v06B | To test learned embeddings in place of gene selection and PCA | The supervised encoder scores best for every model; no gain is significant |
| v07 | To see whether v06 holds on other datasets | Only GSE76809 was run; the question is open |
| v08 | The learning curve of v06 hinted at an advantage with little data | No advantage: the MLP, XGBoost and logistic regression score above the VQC at 10 and 20 samples per class |
| v09 | Too much had changed from v01 to v06 to credit the encoding | Amplitude encoding falls to chance; with bounded inputs the other four encodings lie within 0.05 AUC of one another |
| v09C | To see whether a fixed encoding adds to re-uploading | Every combination scores lower than re-uploading alone |
| v10A | To put gate noise into v08 | Code only; never run |
| v10B | To put gate noise into v09 | Code only; never run |
| v11 | A review found defects of the evaluation in the code of v06 to v09 | Every model but the quantum kernel loses 0.06 to 0.16 AUC; the four best lie within 0.03; no comparison is detectable |
| v12 | v11 had no control for the quantum part of the classifier | Neither control differs detectably from the classifier; the question stays open |
| v13 | A review pointed out that feature selection preceded the inner validation and that the cost belonged to the implementation | The inner estimates were 0.08 to 0.12 too high; no score on the evaluation folds changes detectably; the kernel takes 5 s instead of 2,457 s |
| v14 | A second review named five effects that had not been measured | No model changes detectably; the VQC falls to 0.687 and fifth place; noise costs the kernel more than the classifier |

## The versions

### v01: first comparison

v01 is the starting point. It checks whether a small variational circuit can
tell SSc cases from healthy controls at all, next to a plain neural network.
It takes the 50 probes with the largest variance and one 80/20 split (212
training and 54 test samples), and trains an 8-qubit, 3-layer circuit with
angle encoding (465 parameters) and an MLP with 17,345 parameters. There is
no class balancing and no early stopping.

The MLP reaches an AUC of 0.84 and the quantum model 0.57. The quantum model
detects one of the eight healthy samples in the test set (F1 on the healthy
class 0.18) and takes 355 s to train, against 1.2 s for the MLP.

### v02: class imbalance and encoding

In v01 the quantum model ranked the samples near chance and almost ignored
the smaller class. v02 chooses the probes by mutual information with the
label instead of by variance, adds SMOTE oversampling and a class-weighted
loss, and replaces the circuit with a data re-uploading one, which loads the
inputs again in every layer (8 qubits, 3 layers, 3,729 parameters, 72 of
them in the circuit). It also adds a learning-rate schedule and early
stopping, and the MLP becomes a larger residual network (139,169
parameters).

The quantum model reaches an AUC of 0.88 and an accuracy of 87.0%, the MLP
0.94 and 77.8%. Compared with v01, the quantum AUC rises from 0.57 to 0.88
and its F1 on the healthy class from 0.18 to 0.63. The MLP gains in AUC
(0.84 to 0.94) and loses in accuracy (85.2% to 77.8%). The quantum model now
has the higher accuracy and both F1 scores, and the MLP still ranks the
samples better.

Early stopping picks the epoch on the test set that is then scored. This
stays true, in one form or another, until v11.

### v03: thresholds, cross-validation and an ensemble

The circuit of v02 read one value per qubit, and its result rested on one
split. v03 uses amplitude encoding (64 features in 6 qubits) in a "dressed"
circuit with classical layers before and after it (4,361 parameters). It
adds BorderlineSMOTE, mixup and label smoothing, a decision threshold tuned
by Youden's J, 3-fold cross-validation and a stacking ensemble of the two
models.

On the holdout the quantum model has the best accuracy (96.3%) and an AUC of
0.913; the MLP has an AUC of 0.951 and the ensemble 0.957. Compared with
v02, the holdout AUC rises from 0.88 to 0.91 for the quantum model and from
0.94 to 0.95 for the MLP, and the accuracy from 87.0% to 96.3% and from
77.8% to 94.4%.

The cross-validation AUCs are 0.9975 (quantum) and 0.9909 (MLP). These
values come from leakage: the folds were drawn from the oversampled training
set, so synthetic copies of a sample lie on both sides of a fold. v04 was
made to remove this.

### v04: cross-validation without the leakage

v04 removes the leakage that the cross-validation of v03 exposed and widens
the comparison beyond one quantum and one classical model. Oversampling,
feature selection and scaling are refitted inside each fold, and every model
gets the same folds. A quantum kernel SVM (8 qubits) and XGBoost with fixed
settings are added. The VQC gets measurements in three bases and ZZ gates (6
qubits, 6 layers, 5,619 parameters). The evaluation is a 5-fold CV with
learning curves at four training sizes and paired t-tests.

The CV AUCs are 0.983 for the VQC, 0.975 for the MLP, 0.920 for XGBoost and
0.891 for the quantum kernel. On the holdout they are 0.957 for the MLP,
0.916 for XGBoost, 0.897 for the VQC and 0.736 for the quantum kernel. The
VQC beats XGBoost in CV with p = 0.0147. Compared with v03, the CV AUC of
the VQC falls only from 0.9975 to 0.983, and on the holdout the MLP is again
ahead of the VQC (0.957 against 0.897; in v03, 0.951 against 0.913).

The p-value is that of an uncorrected paired t-test over five folds, which
overstates significance, and v05 already changes the ranking. v04 is the
only version in which a quantum model beats XGBoost by a test.

### v05: the same comparison with another pipeline

v05 checks whether the result of v04 depends on the feature selection, the
oversampling or the split. It uses class weights without synthetic
oversampling, 16 probes chosen by the ANOVA F-test instead of 64 by mutual
information, a 4-qubit VQC (1,405 parameters), a smaller MLP (26,577), a
6-qubit kernel and another split (seed 2024).

The CV AUCs are 0.891 for the MLP, 0.832 for the VQC, 0.825 for XGBoost and
0.693 for the quantum kernel. The MLP beats the VQC by the paired t-test
(p = 0.025), and the VQC ties with XGBoost (p = 0.87). Every model scores
lower in CV than in v04 (VQC 0.983 to 0.832, MLP 0.975 to 0.891, XGBoost
0.920 to 0.825, kernel 0.891 to 0.693), and the order of the first two
reverses. The lead of the VQC in v04 depended on the pipeline.

### v06: tuned baselines and learning curves

v04 and v05 disagreed. In both, XGBoost ran with fixed settings and the MLP
had about 20 times the parameters of the VQC, so neither comparison was like
for like. In v06, XGBoost is tuned over 81 settings by an inner CV, an RBF
SVM is added on the input of the quantum kernel, and the MLP is matched in
size to the VQC (1,617 against 1,473 parameters). The VQC (4 qubits) loads
all 16 features in each of its 8 layers through learned weights, and the
kernel entangles all pairs of its 6 qubits. Oversampling is done inside each
fold. The learning curves have six training sizes with three repeats, and
McNemar's test and effect sizes are reported. An L1 logistic regression,
fixed seeds, the corrected resampled t-test and the Holm correction were
added afterwards.

In the seeded run, tuned XGBoost has the highest AUC (0.892 in CV, 0.938 on
the holdout). The VQC (0.803 / 0.851) is level with the parameter-matched
MLP (0.798 / 0.897) and the RBF SVM (0.812 / 0.872), and has the smallest
spread over the folds (SD 0.045). None of the six planned comparisons
survives the corrected test with the Holm correction. On the learning
curves, at 10% of the training data the VQC is above the MLP and XGBoost and
below the L1 logistic regression. The 0.310 stored for the SVM at that size
is a calibration artefact: scored by its decision function it has 0.690,
level with the VQC. At most larger fractions the MLP is ahead. The first,
unseeded run gave 0.899 / 0.948 for XGBoost and 0.822 / 0.905 for the VQC.

Compared with v05, the tuned XGBoost goes from level with the VQC (0.825
against 0.832) to a clear lead (0.892 against 0.803). The MLP, cut to the
size of the VQC, falls from 0.891 to 0.798 and no longer beats it. The
quantum kernel falls from 0.693 to 0.570.

v06 is the reference pipeline, and every later version reuses its models.
v11 corrects the defects that were later found in its evaluation.

### v06B: learned embeddings

Selecting genes one at a time ignores the correlations between them, and a
learned embedding might serve the models better. v06B changes only the step
that produces the 16 input numbers. It compares ANOVA + PCA (the 64 probes
with the highest F-score, reduced to 16 principal components), a supervised
MLP encoder with a 16-unit bottleneck, and an unsupervised autoencoder with
a 16-unit latent code, each fitted on the training part of a fold. The four
downstream models (VQC, MLP, XGBoost, SVM) are those of v06, with the SVM
ranked by its decision function.

The supervised encoder has the best mean AUC on every model (0.895 to 0.929,
against 0.727 to 0.837 for ANOVA + PCA). The gain is largest for the SVM
(+0.202, *d* = 1.11) and the VQC (+0.182, *d* = 1.33), the two models that
score lowest on ANOVA + PCA. It is +0.096 for the MLP and +0.057 for
XGBoost. No comparison is significant after the Holm correction on five
folds, and the autoencoder adds little.

The models are those of v06, but the numbers cannot be compared with v06.
The ANOVA + PCA arm is a different pipeline from that of v06, which selects
16 probes directly. It also has its own folds, and the run predates the
fixed seeds, so its 0.729 for the VQC cannot be set against the 0.803 of
v06. An earlier run reported an SVM AUC of 0.319 for that arm. This was a
ranking inversion of `predict_proba`, the artefact that v06 shows on its
learning curve, and it is fixed here by ranking on `decision_function`.

### v07: other datasets

Everything up to v06 rests on one dataset, and the learning curve of v06
suggested that the VQC loses less than XGBoost and the SVM when data are
scarce. v07 leaves the models unchanged. A driver runs the cross-validation
of v06 on several datasets and compares every model with the L1 logistic
regression.

Only GSE76809 was run; the labelling rules of the other datasets are
placeholders. On GSE76809 the AUCs are 0.892 for XGBoost, 0.832 for the
logistic regression, 0.812 for the SVM, 0.803 for the VQC, 0.798 for the MLP
and 0.570 for the quantum kernel. The per-fold values are identical to those
of v06 (same folds, same seeds), so v07 adds no evidence yet. One of its
three planned datasets, GSE9285, is a sub-series of GSE76809 and so is not
independent of it. Whether the results hold on other data remains open.

### v08: sample efficiency

The learning curve of v06 mixed less data with fewer controls and had three
repeats per size, so its hint of an advantage with little data needed a
proper test. v08 draws training subsets with a one-to-one class ratio: 20
random subsets per size, with 3 initialisations of the VQC on each, and the
holdout of v06 as the fixed test set. Sizes of 10 and 20 samples per class
were run (the pool has 30 controls). The quantum kernel was left out because
of its runtime.

In the seeded run, at 10 samples per class the AUCs are 0.722 for the MLP,
0.705 for the logistic regression, 0.682 for XGBoost and 0.627 for the VQC.
At 20 they are 0.755 for the MLP, 0.744 for XGBoost, 0.740 for the logistic
regression and 0.697 for the VQC. The hint of v06 is not confirmed. In v06,
at 10% of the data, the VQC had 0.69 against 0.50 for XGBoost. With balanced
classes XGBoost no longer collapses, and the VQC is below all three
classical models. The 0.407 of the SVM at 10 per class is most likely the
calibration artefact of v06 and says nothing about the model.

### v09: encoding ablation

Between v01 and v06 the features, the balancing, the encoding, the depth and
the readout all changed, so the gain could not be credited to the encoding.
v09 changes nothing but the encoding stage of the VQC: angle, dense angle,
amplitude, IQP-type or data re-uploading. The last is the model of v06 and
the reference.

In the seeded run, with the inputs bounded by `tanh`, the mean CV AUCs are
0.803 for data re-uploading, 0.787 for IQP, 0.759 for dense angle, 0.756 for
angle and 0.514 for amplitude. Only the difference between amplitude and
data re-uploading is significant after the Holm correction (adjusted
p = 0.042); the other three encodings are within 0.05 of the reference. A
control run with the same seeds and without the bounding gives 0.553 for
angle, 0.506 for dense angle and 0.666 for IQP, close to the first, unseeded
run (0.548, 0.487, 0.648). The large gaps of that first run were a scaling
artefact: z-scores multiplied by pi wrap around the Bloch circle.

The reference arm reproduces the CV of v06 exactly (0.803), and the best
encoding is still below tuned XGBoost (0.892). For four of the five
encodings the choice makes little difference at this sample size. Amplitude
encoding falls to chance here but is at 0.692 under the corrected protocol
of v11, against 0.732 for the reference, so the collapse does not belong to
the encoding itself.

### v09C: fixed encodings added to re-uploading

If a fixed encoding and the learned re-uploading carry different
information, applying both in every layer might add up. v09 replaces the
encoding. v09C keeps re-uploading and puts each fixed encoding on top of it
in every layer.

The mean 5-fold CV AUCs are 0.812 for re-uploading alone, 0.658 with IQP,
0.587 with amplitude, 0.539 with angle and 0.431 with dense angle. Every
combination lowers the AUC, and the one with dense angle falls below 0.5.
After the Holm correction only the amplitude combination is significant
(adjusted p = 0.032), although the angle and dense-angle combinations lose
more. The test responds to how consistent a loss is across the folds as well
as to its size.

In v09, with bounded inputs, three of the four fixed encodings alone come
within 0.05 of re-uploading. Here, stacked and unbounded, the four cost 0.15
to 0.38. v09C was run before the bounding was added and was not run again,
so part of that loss is the scaling artefact. Its validation fold also
serves both early stopping and scoring.

### v10A and v10B: simulations with noise (not run)

Every version up to v09C simulates without noise, and the two questions most
worth asking under noise were those of v08 (little data) and v09 (the
encoding). v10A puts the VQC of v08 on a density-matrix simulator with a
depolarising channel after every gate, at five noise levels, three sizes and
five subsets. v10B does the same for three encodings of v09 on five folds.
Both train for 40 epochs instead of 80.

Neither was run, and the folders hold code only. As written, v10A asks for
50 samples per class where the pool has 30 controls, and v10B lacks the
input bounding of v09. v14 later simulated gate noise, readout errors and a
finite number of shots for the experiment that the dissertation reports.

### v11: the corrected protocol (the reported experiment)

A review of the code found defects of the evaluation that rewording the
dissertation could not fix, because they were in the code of v06 to v09. v11
corrects them:

- The labels give 280 samples and 52 controls instead of 266 and 38. The
  rules had missed 14 controls, all 12 from blood among them, so the 42
  blood cases had faced no blood control.
- Every split is by patient (130 patients). Before, 37 of the 54 held-out
  samples shared a patient with the training part.
- The cross-validation is five-fold and repeated five times, tested with the
  corrected repeated-CV t-test. Before, there was one five-fold CV.
- Early stopping uses an inner split, and the best weights are restored.
  Before, it read the scored data, and the restore did nothing.
- The quantum kernel is scaled into `[0, sqrt(2*pi)]` and tuned like the
  SVM.
- The SVM is ranked by its decision function, and the encodings read the
  strongest probes first.
- The ablation gains a two-by-two design: the projection learned or frozen,
  loaded in every layer or once.

v11 has no model code of its own. It calls the models of v06 and v09 through
options whose defaults reproduce the earlier results exactly. The run has
346 single-threaded tasks and takes 7 hours on 14 workers.

The AUCs, as CV by patient / held-out fifth of the patients, are
0.748 / 0.711 for the SVM, 0.743 / 0.687 for XGBoost, 0.732 / 0.683 for the
VQC, 0.718 / 0.755 for the MLP, 0.674 / 0.717 for the logistic regression
and 0.669 / 0.574 for the quantum kernel. No comparison is significant, and
the 95% intervals of the VQC's differences from the classical models reach
about 0.10 on either side. In the oesophagus every model is near chance.

Compared with the seeded run of v06 (CV):

| Model | v06 | v11 | Change |
|---|---|---|---|
| XGBoost | 0.892 | 0.743 | -0.149 |
| Logistic regression | 0.832 | 0.674 | -0.158 |
| RBF SVM | 0.812 | 0.748 | -0.064 |
| VQC | 0.803 | 0.732 | -0.071 |
| MLP | 0.798 | 0.718 | -0.080 |
| Quantum kernel | 0.570 | 0.669 | +0.099 |

The lead of XGBoost over the VQC shrinks from 0.089 to 0.011. A separate
decomposition with the fast classical models shows that most of the drop
comes from the splits by patient and the 14 added controls.

With the corrected data the experiment of v08 gives a tie between the VQC
and its size-matched MLP at 10 samples per class (0.582 against 0.582), and
the VQC trails at 20 (0.595 against 0.612), so there is still no advantage
with little data. In the ablation of v09 the five encodings lie within 0.087
AUC and no contrast is significant. Amplitude encoding is no longer at
chance (0.692), and neither factor of the two-by-two design has a detectable
effect.

### v12: controls and diagnostics

The dissertation itself listed three things that v11 lacked: a control for
the quantum part of the classifier, an analysis without the samples that may
have been taken under treatment, and the selected probes and kernel
matrices, which v11 had not kept. v12 changes no file and no number of v11.
It adds 160 tasks on the data, splits and seeds of v11: the classifier
without its entangling gates, 12 fixed random features in place of the
circuit, the kernel matrices, the 16 probes selected in each split, and the
experiment again without 84 follow-up biopsies.

The two controls score 0.6797 and 0.7020 against 0.7318 for the classifier.
The differences of -0.0521 (p = 0.23) and -0.0298 (p = 0.58) are not
detectable. The quantum kernel matrix is far closer to the identity than the
RBF matrix (median off-diagonal entry 0.037 against 0.603). Over the 25
splits 66 different probes are selected, one of them in all 25. Without the
follow-up biopsies no comparison is significant.

v12 is the first direct test of whether the circuit adds anything, and it is
inconclusive: the design detects about 0.1 AUC, and neither control is that
far from the classifier. It was designed after the results of v11 were
known.

### v13: answers to a review of the thesis

A review made four points that needed a computation: in v11 the 16 probes
are selected before the inner splits that tune and stop the models; the
held-out intervals resample samples, although samples cluster within
patients; the cost of the quantum models was that of one implementation; and
the thesis argued that the readout is blind to correlations between qubits.

In v13, probe selection, scaling and PCA (stages 8 to 11) are fitted inside
the inner splits, with the model code of v06 unchanged. The held-out
bootstrap draws patients. The kernel is computed from state vectors, and the
classifier runs one circuit per batch. The operators of the readout are
derived. The run has 86 tasks.

The inner estimates of v11 were 0.08 to 0.12 AUC too high, and the nested
search picks another setting in most splits. On the evaluation folds no
model changes detectably: the AUCs are 0.7591 for the SVM, 0.7400 for
XGBoost, 0.7195 for the MLP, 0.7096 for the VQC, 0.6763 for the quantum
kernel and 0.6622 for the logistic regression. The held-out intervals widen
by 0.05 to 0.13. The kernel arm takes 5.3 s instead of 2,457 s, which is
about 30 times its twin instead of 6,800. An epoch of the classifier takes
0.47 s instead of 9.63 s, about 50 times its twin instead of 990. Each
single-qubit readout equals a product of Pauli operators on two to four
qubits, so the readout does see correlations.

Compared with v11, the VQC falls from 0.7318 to 0.7096 and is now 0.0099
below its twin, where it was 0.0134 above. The reading that v12 gave of its
control without entangling gates is corrected. v13 was designed after the
results of v11 and v12 were known.

### v14: what a second review left open

A second review named statements that said more than had been measured. Five
could be measured: what it costs that the first preprocessing stages are
fitted on all samples, a paired comparison on the held-out set, the other
experiments with nested stages, the kernel with each state prepared once,
and the effect of noise.

v13 nested stages 8 to 11 for the main experiment only. v14 also moves
stages 3 to 6 (complete probes, log transform, quantile normalisation,
variance filter) inside the splits, in two runs. It repeats in the same way
the ablation, learning curve and sample-efficiency experiment of v11 and the
controls and follow-up analysis of v12. It adds a density-matrix simulation
with depolarising gates, readout errors and shots on the reported
experiment, which is what v10A and v10B had planned for the earlier ones.
The run has 620 tasks and takes 7.6 hours on 26 workers.

Mean CV AUC in the four runs:

| Model | v11 | v13 | v14, stages 3 to 6 in the split | v14, every stage nested |
|---|---|---|---|---|
| VQC | 0.7318 | 0.7096 | 0.6919 | 0.6869 |
| MLP (its twin) | 0.7184 | 0.7195 | 0.7203 | 0.7134 |
| RBF SVM | 0.7484 | 0.7591 | 0.7049 | 0.7264 |
| XGBoost | 0.7431 | 0.7400 | 0.7504 | 0.7449 |
| Quantum kernel | 0.6688 | 0.6763 | 0.6427 | 0.6576 |
| Logistic regression | 0.6745 | 0.6622 | 0.6885 | 0.6948 |

No model changes detectably, but the runs resolve a change only to about
0.10 to 0.19 AUC. No comparison is detectable after both corrections. One
has a corrected p below 0.05 before the Holm correction (quantum kernel
against XGBoost, 0.0418, then 0.2507). On the held-out set none of the six
paired intervals excludes zero. The ablation range is 0.0506 (v11: 0.0867),
and the reference is fourth of five. The two controls lie +0.0014 and
-0.0143 from the classifier (v12: -0.0521 and -0.0298). With each state
prepared once the kernel arm takes 3.1 s, about 18 times its twin. Under
noise the classifier stays within 0.011 AUC with 1,000 shots or more, and
the kernel loses 0.147 at the strongest noise with 1,000 shots.

The verdict is the same in all four runs, but the VQC scores lower in each
stricter one and is fifth of the six models with every stage nested, 0.0265
below its twin. The reported run (v11) is the most favourable of the four to
it. v14 was designed after the results of v11, v12 and v13 were known.

## What the versions show together

- The conclusion about a quantum advantage changes from version to version
  with the pipeline alone. v02 and v03 favour the quantum model on some
  metrics, v04 gives it the highest CV AUC, v05 to v09 show no advantage
  once the design is tightened, and v11 removes what was left of the
  differences.
- The evaluation moved the scores more than the models did. From v06 to v11
  the models are the same, and the classical ones lose 0.06 to 0.16 AUC and
  the VQC 0.07.
- Each run that fits more of the preprocessing inside the splits (v13, v14)
  places the VQC lower, while its size-matched MLP stays within 0.005 of its
  v11 score.
- Holdout, cross-validation and ablation can rank the models differently.
  The README of each version says which of them a conclusion comes from.
- The encoding matters less than it first seemed. Amplitude encoding falls
  to chance in v09 but not under the corrected protocol of v11. With bounded
  inputs, the angle, dense-angle and IQP encodings come within 0.05 of data
  re-uploading (v09, seeded run). The earlier conclusion that re-uploading
  alone drives the performance came from inputs that were scaled wrongly.
- v05, v07, v08 and v11 to v14 are neutral to negative for the quantum
  models and are documented as such.
- v12, v13 and v14 were designed with the earlier results known. They say
  so, and they change no number of v11.

## Reproducibility

The first runs of v06, v07 and v08 did not seed PyTorch (in v08 this
concerned the MLP), so the VQC and MLP numbers changed from run to run: the
mean CV AUC of the VQC lay between 0.78 and 0.83 over five runs. The drivers
were then changed and the experiments run again. The results under
`vNN/results/` for v06, v07, v08 and v09 are those of the seeded runs, each
with the console logs, the commands, the package list and the data checksums
of the run. The earlier, unseeded results are in `vNN/results/old/`. Each
`results/` folder has a README that describes its files.

In the current drivers:

- Every driver calls `seed_everything(2026)` and passes an explicit
  `init_seed` to each VQC and MLP training. The seed is a fixed function of
  what is trained (fold, held-out run, learning-curve point); see
  [`shared/seed_utils.py`](shared/seed_utils.py). A training does not depend
  on which models ran before it.
- v06 (cross-validation), v07 and the reference arm of v09 use the same
  per-fold seed and report identical AUCs.
- XGBoost uses one thread per fit (`n_jobs=1`). With row and column
  subsampling its trees depend on the thread count, so the result used to
  depend on the number of cores of the machine.
- The v06, v07, v08 and v09 drivers accept `--out-dir`, which writes the
  results somewhere other than `results/`, and v06 accepts
  `--stages holdout cv curves`. A run restricted to some stages, sizes
  (`--n-per-class`) or encodings (`--encodings`) reproduces the
  corresponding part of a full run exactly.
- The scripts should be run inside the activated environment
  (`conda activate <env>`). Calling the environment's `python.exe` directly
  can crash on Windows.

Two things still depend on the machine: the library versions (record them
with `pip freeze` next to every result) and the last bits of the PCA
projection, which change with the number of BLAS threads (about 1e-14).

v11 to v14 store more: every split (`v11/results/splits.json`), the score of
every model on every split (`results/parts/`), the code as it ran
(`results/code_snapshot/`), the launch log and the package list. Their
`results/SUMMARY.md` files can be regenerated byte for byte from the stored
task results. A task whose result file exists is skipped, so a new run needs
another output folder.

## Dataset

| Property | v01 to v10B | v11 to v14 |
|---|---|---|
| Series | GSE76809, platform GPL6480 (280 of its 577 samples) | The same |
| Labelled samples | 266 (228 SSc / 38 controls) | 280 (228 SSc / 52 controls) |
| Controls from blood | None; the label rules missed all 12 | 12 |
| Splits | Per sample | By patient (130 patients) |
| Evaluation | One 5-fold CV and a holdout of 54 samples (v01, v02: holdout only; v03: 3-fold CV) | 5-fold CV repeated five times, and a held-out fifth of the patients (56 samples) |
| Primary metric | AUC-ROC | AUC-ROC |
