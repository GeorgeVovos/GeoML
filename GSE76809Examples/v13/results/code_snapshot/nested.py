"""Stages 8 to 11 inside the inner splits (v13).

In v11 the 16 probes are selected, and stages 9 to 11 fitted, once on the
training part of a split. The inner validation that tunes the classical models
and the quantum kernel, and the inner split that stops the two neural models,
then work on those features, so the inner validation samples have taken part,
with their labels, in the choice of the features on which they are scored.
The evaluation fold and the held-out set are not affected.

Here the stages are fitted again inside every inner split:

tuned models   Each candidate setting is scored on inner folds whose features
               come from the inner training part alone. The chosen setting is
               then fitted on the features of the whole training part, exactly
               as in v11, so with the same setting the model is the model of
               v11.
neural models  The inner split is drawn first. The stages are fitted on its
               fitting part; the early-stopping part and the evaluation fold
               are transformed with them.

No file of v06 to v12 is changed. The model functions of v06 are called as
they are; while they run, the name ``GridSearchCV`` in their modules points to
``Search`` below, and the kernel matrix is computed from state vectors.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "v11"))
import run_task as R11  # noqa: E402  (v11's task runner; loads the models of v06)

D = R11.D
import model_classical_svm as _SVM  # noqa: E402
import model_classical_xgb as _XGB  # noqa: E402
import model_quantum_kernel as QK  # noqa: E402
import shared.model_classical_logreg as _LR  # noqa: E402

_PATCHED = (_XGB, _SVM, _LR, QK)


# --------------------------------------------------------------------------- #
# Stages 8 to 11 as a transformer
# --------------------------------------------------------------------------- #

class FoldStages(BaseEstimator, TransformerMixin):
	"""Stages 8 to 11 of the pipeline, with the settings of v11.

	kind="std": the 16 selected probes, standardised (stages 8 and 9).
	kind="pca": their six principal components scaled to [0, sqrt(2 pi)]
	(stage 10), the input of the two kernel models.
	"""

	def __init__(self, kind="std"):
		self.kind = kind

	def fit(self, X, y):
		f, _ = f_classif(X, y)
		f = np.nan_to_num(f, nan=0.0)
		self.top_ = np.argsort(f)[::-1][:D.N_FEATURES]
		self.scaler_ = StandardScaler().fit(X[:, self.top_])
		if self.kind == "pca":
			Z = self.scaler_.transform(X[:, self.top_])
			self.pca_ = PCA(n_components=D.PCA_COMPONENTS, random_state=D.SEED).fit(Z)
			self.range_ = MinMaxScaler(feature_range=(0, D.PCA_RANGE), clip=True).fit(self.pca_.transform(Z))
		return self

	def transform(self, X):
		Z = self.scaler_.transform(X[:, self.top_])
		if self.kind == "pca":
			Z = self.range_.transform(self.pca_.transform(Z))
		return Z


# --------------------------------------------------------------------------- #
# The quantum kernel from state vectors
# --------------------------------------------------------------------------- #

def feature_states(X):
	"""State vector of v06's feature map for every row of X."""
	import pennylane as qml
	dev = qml.device("default.qubit", wires=QK.N_QUBITS)

	@qml.qnode(dev, interface="numpy")
	def state(x):
		for _ in range(QK.DEPTH):
			for q in range(QK.N_QUBITS):
				qml.Hadamard(wires=q)
			for q in range(QK.N_QUBITS):
				qml.RZ(x[q], wires=q)
			for i in range(QK.N_QUBITS):
				for j in range(i + 1, QK.N_QUBITS):
					qml.CNOT(wires=[i, j])
					qml.RZ(x[i] * x[j], wires=j)
					qml.CNOT(wires=[i, j])
		return qml.state()

	return np.array([np.asarray(state(x), dtype=np.complex128) for x in X])


def kernel_from_states(X1, X2, circuit=None, symmetric=False):
	"""K[i, j] = |<phi(x1_i)|phi(x2_j)>|^2, the quantity that v06's
	compute-uncompute circuit returns for the pair. Same signature as v06's
	``compute_kernel_matrix``; the circuit is not used."""
	S1 = feature_states(X1)
	S2 = S1 if symmetric else feature_states(X2)
	K = np.abs(S1 @ S2.conj().T) ** 2
	if symmetric:
		K = np.triu(K) + np.triu(K, 1).T
	return K


# --------------------------------------------------------------------------- #
# The stand-in for GridSearchCV
# --------------------------------------------------------------------------- #

class Search:
	"""Stands in for ``GridSearchCV`` inside the model functions of v06.

	mode "plain"   the search of v11: every inner fold uses the features of
	               the whole training part.
	mode "nested"  stages 8 to 11 are fitted on the training part of every
	               inner fold, from the raw rows in ``raw``.

	In both modes the chosen setting is fitted on the features of the whole
	training part, as ``GridSearchCV(refit=True)`` does.
	"""

	mode = "plain"
	raw = None          # the rows of the training part before stage 8
	last = None         # what the last search chose

	def __init__(self, estimator, param_grid, cv=None, scoring=None, n_jobs=None, refit=True):
		self.estimator, self.param_grid = estimator, param_grid
		self.cv, self.scoring, self.n_jobs = cv, scoring, n_jobs

	def fit(self, X, y, groups=None):
		y = np.asarray(y)
		if Search.mode == "plain":
			gs = GridSearchCV(self.estimator, self.param_grid, cv=self.cv, scoring=self.scoring,
							  n_jobs=self.n_jobs, refit=True).fit(X, y, groups=groups)
			self.best_params_, self.best_score_ = dict(gs.best_params_), float(gs.best_score_)
			self.best_estimator_ = gs.best_estimator_
		else:
			assert Search.raw is not None and len(Search.raw) == len(y), "raw rows not set"
			assert self.scoring == "roc_auc"
			if getattr(self.estimator, "kernel", None) == "precomputed":
				best, score = self._kernel_search(y, groups)
			else:
				kind = "pca" if isinstance(self.estimator, SVC) else "std"
				pipe = Pipeline([("prep", FoldStages(kind)), ("clf", clone(self.estimator))])
				gs = GridSearchCV(pipe, {"clf__" + k: v for k, v in self.param_grid.items()}, cv=self.cv,
								  scoring=self.scoring, n_jobs=self.n_jobs, refit=False).fit(Search.raw, y, groups=groups)
				best = {k[len("clf__"):]: v for k, v in gs.best_params_.items()}
				score = float(gs.best_score_)
			self.best_params_, self.best_score_ = best, score
			self.best_estimator_ = clone(self.estimator).set_params(**best).fit(X, y)
		Search.last = {"mode": Search.mode, "best_params": dict(self.best_params_),
					   "inner_auc": float(self.best_score_)}
		return self

	def _kernel_search(self, y, groups):
		"""Inner validation of the penalty constant on kernels built from
		features of the inner training part. The first of several equally
		good values wins, as in GridSearchCV."""
		(name, values), = self.param_grid.items()
		scores = np.zeros((len(values), self.cv.get_n_splits()))
		for f, (a, b) in enumerate(self.cv.split(np.zeros(len(y)), y, groups)):
			prep = FoldStages("pca").fit(Search.raw[a], y[a])
			A, B = prep.transform(Search.raw[a]), prep.transform(Search.raw[b])
			K_in, K_out = kernel_from_states(A, A, symmetric=True), kernel_from_states(B, A)
			for i, v in enumerate(values):
				svm = clone(self.estimator).set_params(**{name: v}).fit(K_in, y[a])
				scores[i, f] = roc_auc_score(y[b], svm.decision_function(K_out))
		mean = scores.mean(axis=1)
		i = int(np.argmax(mean))
		return {name: values[i]}, float(mean[i])


@contextmanager
def searching(mode, raw=None):
	"""Run the model functions of v06 with ``Search`` in place of GridSearchCV
	and the kernel matrix from state vectors."""
	saved = [m.GridSearchCV for m in _PATCHED], QK.compute_kernel_matrix
	Search.mode, Search.raw, Search.last = mode, raw, None
	for m in _PATCHED:
		m.GridSearchCV = Search
	QK.compute_kernel_matrix = kernel_from_states
	try:
		yield
	finally:
		for m, g in zip(_PATCHED, saved[0]):
			m.GridSearchCV = g
		QK.compute_kernel_matrix = saved[1]
		Search.mode, Search.raw = "plain", None


# --------------------------------------------------------------------------- #
# The two neural models
# --------------------------------------------------------------------------- #

def neural_inputs(d, tr, va, seed, nested):
	"""Fold data and keyword arguments for the quantum classifier and its twin.

	nested=False reproduces v11: the stages are fitted on the whole training
	part and the inner split is drawn afterwards. nested=True draws the inner
	split first and fits the stages on its fitting part.
	"""
	y_tr, g_tr = d["y"][tr], d["patient"][tr]
	fit, stop = D.inner_split(y_tr, g_tr, seed)
	if nested:
		fd = R11.features(d, tr[fit], np.concatenate([tr[stop], va]))
		X_fit, X_stop, X_val = fd["X_train"], fd["X_val"][:len(stop)], fd["X_val"][len(stop):]
	else:
		fd = R11.features(d, tr, va)
		X_fit, X_stop, X_val = fd["X_train"][fit], fd["X_train"][stop], fd["X_val"]
	nd = {"X_train": X_fit, "y_train": y_tr[fit], "X_val": X_val, "y_val": d["y"][va]}
	kw = {"stop_data": (X_stop, y_tr[stop]), "restore_best": True}
	info = {"n_fit": int(len(fit)), "n_stop": int(len(stop)),
			"stop_controls": int((y_tr[stop] == 0).sum()), "nested": bool(nested)}
	return nd, kw, info


def shared_probes(d, tr, seed):
	"""How many of the 16 probes chosen on the whole training part are also
	chosen on the fitting part of the inner split."""
	y_tr, g_tr = d["y"][tr], d["patient"][tr]
	fit, _ = D.inner_split(y_tr, g_tr, seed)
	whole = FoldStages().fit(d["X"][tr], y_tr).top_
	part = FoldStages().fit(d["X"][tr[fit]], y_tr[fit]).top_
	return int(len(set(whole.tolist()) & set(part.tolist())))
