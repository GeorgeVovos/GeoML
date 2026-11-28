"""Stages 3 to 6 of the preprocessing inside the splits (v14).

The pipeline of the thesis fits its stages 3 to 6 once, on all 280 samples
(``data_v11._load_from_csv``): probes with a missing value are dropped, the
values are shifted and log-transformed, every probe is mapped to a normal
distribution by its quantiles, and the half of the probes with the larger
variance is kept. None of these stages reads a label, but each of them reads
the samples on which the models are later scored.

``GlobalStages`` is the same code as a transformer that is fitted on some of
the rows and applied to others. Fitted on all rows it returns the matrix of
v11 exactly (task ``check:stages``). Two things have to be decided for rows
that were not in the fit, and both are decided from the fitted rows alone:

missing value   A probe is kept if it has no missing value in the fitted
                rows. Another row can have one; it gets the median of the
                probe in the fitted rows.
shift           The shift of stage 4 is the smallest value of the fitted
                rows. A smaller value of another row is raised to it, so that
                the logarithm exists; the quantile transformation would map it
                to its lower bound in any case.

``Search`` stands in for ``GridSearchCV`` inside the model functions of v06,
as in v13, and fits stages 3 to 6 and 8 to 11 on the training part of every
inner fold. No file of v06 to v13 is changed.
"""

from __future__ import annotations

import sys
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import get_scorer
from sklearn.model_selection import ParameterGrid
from sklearn.preprocessing import QuantileTransformer

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "v13"))
import nested as N  # noqa: E402  (v13: stages 8 to 11, the state-vector kernel; loads v11's task runner)

R11, D, QK = N.R11, N.D, N.QK
_PATCHED = N._PATCHED
V11_RESULTS = _ROOT / "v11" / "results"


# --------------------------------------------------------------------------- #
# The values before stage 3
# --------------------------------------------------------------------------- #

def load_raw(d, cache_path):
	"""Expression values of the 280 samples before stage 3, missing values
	included; rows in the order of ``d``. Probes without any value are left out."""
	cache_path = Path(cache_path)
	if cache_path.exists():
		with np.load(cache_path, allow_pickle=False) as z:
			raw = {k: z[k] for k in z.files}
	else:
		from preprocess_gse76809 import DATA_DIR
		expr = pd.read_csv(DATA_DIR / "GSE76809_expression_matrix.csv", index_col=0, low_memory=False)
		X = expr[[str(s) for s in d["sample_id"]]].T.astype(np.float64)
		X = X.loc[:, X.notna().any(axis=0)]
		raw = {"X": np.asarray(X.values, dtype=np.float64),
			   "probe_ids": np.array([str(c) for c in X.columns], dtype=str),
			   "sample_id": np.array([str(s) for s in X.index], dtype=str)}
		cache_path.parent.mkdir(parents=True, exist_ok=True)
		tmp = cache_path.with_name(cache_path.stem + ".tmp.npz")
		np.savez_compressed(tmp, **raw)
		tmp.replace(cache_path)
	assert np.array_equal(raw["sample_id"], d["sample_id"]), "the rows are not those of v11"
	return raw


# --------------------------------------------------------------------------- #
# Stages 3 to 6 as a transformer
# --------------------------------------------------------------------------- #

class GlobalStages:
	"""Stages 3 to 6 as ``data_v11._load_from_csv`` applies them to all samples."""

	def fit(self, R):
		self.complete_ = ~np.isnan(R).any(axis=0)                 # stage 3
		X = R[:, self.complete_]
		self.min_ = float(X.min())                                # stage 4
		self.median_ = np.median(X, axis=0)
		X = self._log(X)
		self.qt_ = QuantileTransformer(n_quantiles=min(100, X.shape[0]), output_distribution="normal",
									   random_state=D.SEED).fit(X)     # stage 5
		var = pd.DataFrame(self.qt_.transform(X)).var(axis=0)     # stage 6
		self.keep_ = (var > var.quantile(0.50)).values
		self.columns_ = np.where(self.complete_)[0][self.keep_]   # columns of R that are kept
		return self

	def _log(self, X):
		if self.min_ <= 0:
			X = X - self.min_ + 1
		return np.log2(X + 1)

	def transform(self, R):
		X = R[:, self.complete_]
		missing = np.isnan(X)
		if missing.any():
			X = np.where(missing, self.median_, X)
		return self.qt_.transform(self._log(np.maximum(X, self.min_)))[:, self.keep_]


def with_stages(raw, d, rows, cache=None):
	"""``d`` with the matrix that stages 3 to 6 give when they are fitted on ``rows``."""
	key = np.asarray(rows).tobytes()
	if cache is not None and key in cache:
		return cache[key]
	g = GlobalStages().fit(raw["X"][rows])
	out = dict(d, X=g.transform(raw["X"]), probe_ids=raw["probe_ids"][g.columns_], columns=g.columns_,
			   probes_complete=int(g.complete_.sum()))
	if cache is not None:
		cache[key] = out
	return out


def stage_report(raw, d, d2, tr, va):
	"""What stages 3 to 8 give on a training part, next to v11 on the same part."""
	top = N.FoldStages().fit(d2["X"][tr], d["y"][tr]).top_
	ref = N.FoldStages().fit(d["X"][tr], d["y"][tr]).top_
	cols = d2["columns"][top]
	return {"probes_complete": d2["probes_complete"], "probes_kept": int(d2["X"].shape[1]),
			"probes_kept_v11": int(d["X"].shape[1]),
			"kept_also_in_v11": int(len(set(d2["probe_ids"]) & set(d["probe_ids"]))),
			"selected_shared_with_v11": int(len(set(d2["probe_ids"][top]) & set(d["probe_ids"][ref]))),
			"selected_complete_in_all_samples": int((~np.isnan(raw["X"][:, cols]).any(axis=0)).sum()),
			"evaluation_values_imputed": int(np.isnan(raw["X"][va][:, cols]).sum()),
			"evaluation_values": int(len(va) * len(cols))}


# --------------------------------------------------------------------------- #
# The quantum kernel from state vectors, each prepared once
# --------------------------------------------------------------------------- #

class States:
	"""State vectors of v06's feature map, kept by input row.

	``kernel`` has the signature of v06's ``compute_kernel_matrix`` and returns
	what v13's ``kernel_from_states`` returns. v13 prepares the states of both
	arguments at every call, so the training states are prepared again for the
	test matrix; here a row is prepared once.
	"""

	def __init__(self):
		self.store, self.prepared = {}, 0

	def of(self, X):
		X = np.ascontiguousarray(X, dtype=np.float64)
		new = [i for i, x in enumerate(X) if x.tobytes() not in self.store]
		if new:
			for i, s in zip(new, N.feature_states(X[new])):
				self.store[X[i].tobytes()] = s
			self.prepared += len(new)
		return np.array([self.store[x.tobytes()] for x in X])

	def kernel(self, X1, X2, circuit=None, symmetric=False):
		S1 = self.of(X1)
		S2 = S1 if symmetric else self.of(X2)
		K = np.abs(S1 @ S2.conj().T) ** 2
		if symmetric:
			K = np.triu(K) + np.triu(K, 1).T
		return K


# --------------------------------------------------------------------------- #
# The stand-in for GridSearchCV
# --------------------------------------------------------------------------- #

_AUC = get_scorer("roc_auc")


class Search:
	"""Stands in for ``GridSearchCV`` inside the model functions of v06.

	Every candidate setting is scored on the inner folds, with the stages
	fitted on the training part of the inner fold alone: stages 3 to 6 and 8
	to 11 from the values before stage 3 (``glob=True``), or stages 8 to 11
	from the matrix after stage 6 (``glob=False``, the search of v13, used
	only to check this class against the stored results of v13). The chosen
	setting is then fitted on the features that the model function passes in,
	those of the whole training part, as ``GridSearchCV(refit=True)`` does.
	The first of several equally good settings wins, as in GridSearchCV.
	"""

	raw = None          # the rows of the training part
	glob = True
	last = None         # what the last search chose
	cache = None        # stage-6 matrices of the inner folds, shared by the models of a task
	states = None

	def __init__(self, estimator, param_grid, cv=None, scoring=None, n_jobs=None, refit=True):
		self.estimator, self.param_grid, self.cv, self.scoring = estimator, param_grid, cv, scoring

	def _features(self, kind, a, b, y):
		key = a.tobytes()
		if key not in Search.cache:
			if Search.glob:
				g = GlobalStages().fit(Search.raw[a])
				Search.cache[key] = (g.transform(Search.raw[a]), g.transform(Search.raw[b]))
			else:
				Search.cache[key] = (Search.raw[a], Search.raw[b])
		Za, Zb = Search.cache[key]
		s = N.FoldStages(kind).fit(Za, y[a])
		return s.transform(Za), s.transform(Zb)

	def fit(self, X, y, groups=None):
		from sklearn.svm import SVC
		y = np.asarray(y)
		assert Search.raw is not None and len(Search.raw) == len(y), "rows of the training part not set"
		assert self.scoring == "roc_auc"
		precomputed = getattr(self.estimator, "kernel", None) == "precomputed"
		kind = "pca" if isinstance(self.estimator, SVC) else "std"
		grid = list(ParameterGrid(self.param_grid))
		scores = np.full((len(grid), self.cv.get_n_splits()), np.nan)
		for f, (a, b) in enumerate(self.cv.split(np.zeros(len(y)), y, groups)):
			A, B = self._features(kind, a, b, y)
			if precomputed:
				A, B = Search.states.kernel(A, A, symmetric=True), Search.states.kernel(B, A)
			for i, params in enumerate(grid):
				try:
					scores[i, f] = _AUC(clone(self.estimator).set_params(**params).fit(A, y[a]), B, y[b])
				except ValueError:          # an inner fold without both classes: no score, as in GridSearchCV
					pass
		mean = scores.mean(axis=1)
		i = int(np.nanargmax(mean)) if np.isfinite(mean).any() else 0
		self.best_params_, self.best_score_ = dict(grid[i]), float(mean[i])
		self.best_estimator_ = clone(self.estimator).set_params(**grid[i]).fit(X, y)
		Search.last = {"best_params": dict(self.best_params_), "inner_auc": self.best_score_,
					   "settings_without_score": int(np.isnan(mean).sum())}
		return self


@contextmanager
def searching(rows, glob=True):
	"""Run the model functions of v06 with ``Search`` in place of GridSearchCV
	and the kernel matrix from state vectors."""
	saved = [m.GridSearchCV for m in _PATCHED], QK.compute_kernel_matrix
	Search.raw, Search.glob, Search.last, Search.cache, Search.states = rows, glob, None, {}, States()
	for m in _PATCHED:
		m.GridSearchCV = Search
	QK.compute_kernel_matrix = Search.states.kernel
	try:
		yield
	finally:
		for m, g in zip(_PATCHED, saved[0]):
			m.GridSearchCV = g
		QK.compute_kernel_matrix = saved[1]
		Search.raw, Search.cache, Search.states = None, None, None


@contextmanager
def plain():
	"""The search of v11 as it is; only the kernel matrix comes from state vectors."""
	saved = QK.compute_kernel_matrix
	QK.compute_kernel_matrix = States().kernel
	try:
		yield
	finally:
		QK.compute_kernel_matrix = saved


# --------------------------------------------------------------------------- #
# The neural models
# --------------------------------------------------------------------------- #

def neural_inputs(raw, d, tr, va, seed, early, cache=None):
	"""Fold data and keyword arguments for a neural model, with every stage
	fitted on the rows on which the model is fitted: the fitting part of the
	inner split when the model stops early, the whole training part otherwise."""
	y_tr, g_tr = d["y"][tr], d["patient"][tr]
	if early:
		fit, _ = D.inner_split(y_tr, g_tr, seed)
		d2 = with_stages(raw, d, tr[fit], cache)
		return N.neural_inputs(d2, tr, va, seed, nested=True)
	d2 = with_stages(raw, d, tr, cache)
	return R11.neural_inputs(R11.features(d2, tr, va), y_tr, g_tr, seed, False)
