"""Run one task of the v11 corrected protocol and write its result file.

A task is one group of models on one split, so that the whole protocol can
run as many single-threaded processes in parallel (see launch.py) and resume
after an interruption. Task names:

  prepare                          load the data once, write the cache and splits.json
  holdout:neural:s{s}              VQC + MLP on the held-out split, seed s (0-4)
  holdout:classical                XGBoost, RBF SVM, L1 logistic regression
  holdout:qk                       quantum kernel
  cv:r{r}:k{k}:vqc                 VQC on fold k of repeat r
  cv:r{r}:k{k}:other               MLP, XGBoost, RBF SVM, L1 logistic regression
  cv:r{r}:k{k}:qk                  quantum kernel
  curve:f{i}:p{p}:vqc|other|qk     learning curve, fraction index i, repetition p
  eff:n{n}:s{s}                    sample efficiency (v08 design), n per class, subsample s
  abl:{encoding}:r{r}:k{k}         encoding ablation (v09 model), fold k of repeat r

The protocol (what differs from v06-v09, with the defect codes of Table 16):
  labels corrected, 280 samples / 52 controls (D12)            data_v11
  every split by patient, stratified on label x tissue (D17)    data_v11
  inner tuning CV of the classical models by patient (D17)      groups=
  probes in descending order of F (D4)                          descending=True
  kernel inputs in [0, sqrt(2 pi)], clipped (D5)                pca_range, clip_pca
  quantum kernel C tuned like the RBF SVM (unequal tuning)      tune_C=True
  RBF SVM ranked by its decision function (D16)                 score="decision"
  neural models: early stopping on an inner patient-grouped
    split of the training data, best checkpoint restored
    (D13, D14); in the learning curve and the sample-efficiency
    sweep, the full schedule without early stopping              stop_data, restore_best
  5 x 5 repeated CV with a new initialisation seed per split    data_v11.cv_seed
  held-out run: synthetic balancing as in the folds, 5 seeds    holdout:neural:s{s}

Set V11_SMOKE=1 for a fast run that only exercises the code (4 epochs,
small kernels); its numbers mean nothing.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve().parent
_ROOT = _THIS.parent
sys.path.insert(0, str(_THIS))
sys.path.insert(0, str(_ROOT / "v06"))
sys.path.insert(0, str(_ROOT))
sys.path.append(str(_ROOT / "v09"))      # quantum_encodings (v09's VQC is loaded below)

import data_v11 as D  # noqa: E402
from shared.seed_utils import seed_everything  # noqa: E402
from shared.subsampling import stratified_subsample  # noqa: E402
from shared.model_classical_logreg import train_classical_logreg  # noqa: E402
from preprocess_gse76809 import build_fold_features  # noqa: E402
from model_quantum_vqc import train_quantum_vqc  # noqa: E402
from model_classical_mlp import train_classical_mlp  # noqa: E402
from model_classical_svm import train_classical_svm  # noqa: E402
from model_classical_xgb import train_classical_xgb  # noqa: E402
from model_quantum_kernel import train_quantum_kernel  # noqa: E402

_spec = importlib.util.spec_from_file_location(
	"v09_model_quantum_vqc", _ROOT / "v09" / "model_quantum_vqc.py")
_v09 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_v09)
train_encoding_vqc = _v09.train_quantum_vqc

SMOKE = os.environ.get("V11_SMOKE") == "1"
EPOCHS = 4 if SMOKE else 80                 # main schedule (v06)
CURVE_EPOCHS = 4 if SMOKE else 60           # learning curve (v06)
EFF_EPOCHS = 4 if SMOKE else 80             # sample efficiency (v08)
PATIENCE = 1 if SMOKE else 15
FRACTIONS = [0.10, 0.20, 0.30, 0.50, 0.75, 1.0]
QK_MIN_FRACTION = 0.30                      # as in v06
EFF_N_PER_CLASS = [10, 20]                  # the two sizes the dissertation reports (v08)
EFF_SUBSAMPLES = 20
EFF_VQC_INITS = 3
N_HOLDOUT_SEEDS = 5


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #

def features(d, tr, va):
	fd = build_fold_features(
		d["X"][tr], d["y"][tr], d["X"][va],
		n_features=D.N_FEATURES, pca_components=D.PCA_COMPONENTS,
		random_state=D.SEED, descending=True, pca_range=D.PCA_RANGE, clip_pca=True)
	fd["y_val"] = d["y"][va]
	return fd


def pack(res, t0, va, extra=None):
	out = {
		"auc": float(res["auc_roc"]),
		"accuracy": float(res["accuracy"]),
		"f1": float(res["f1_score"]),
		"scores": [float(v) for v in np.ravel(res["predictions"])],
		"pred_binary": [int(v) for v in np.ravel(res["pred_binary"])],
		"idx": [int(i) for i in va],
		"time_s": time.time() - t0,
	}
	for k in ("best_params", "best_val_auc", "best_epoch", "last_epoch",
			  "init_seed", "restored_best"):
		if k in res:
			v = res[k]
			out[k] = v if not isinstance(v, (np.floating, np.integer)) else v.item()
	if extra:
		out.update(extra)
	return out


def neural_inputs(fd, y_tr, g_tr, seed, early):
	"""Fold data and keyword arguments for the VQC / MLP / v09 VQC."""
	if early:
		fit, stop = D.inner_split(y_tr, g_tr, seed)
		nd = {"X_train": fd["X_train"][fit], "y_train": y_tr[fit],
			  "X_val": fd["X_val"], "y_val": fd["y_val"]}
		kw = {"stop_data": (fd["X_train"][stop], y_tr[stop]), "restore_best": True}
		info = {"n_fit": int(len(fit)), "n_stop": int(len(stop)),
				"stop_controls": int((y_tr[stop] == 0).sum())}
	else:
		nd = {"X_train": fd["X_train"], "y_train": y_tr,
			  "X_val": fd["X_val"], "y_val": fd["y_val"]}
		kw = {"early_stopping": False}
		info = {"n_fit": int(len(y_tr)), "n_stop": 0}
	return nd, kw, info


def run_vqc(fd, y_tr, g_tr, va, seed, epochs, early):
	nd, kw, info = neural_inputs(fd, y_tr, g_tr, seed, early)
	t0 = time.time()
	res = train_quantum_vqc(nd, epochs=epochs, patience=PATIENCE, init_seed=seed, **kw)
	return pack(res, t0, va, info)


def run_mlp(fd, y_tr, g_tr, va, seed, epochs, early):
	nd, kw, info = neural_inputs(fd, y_tr, g_tr, seed, early)
	t0 = time.time()
	res = train_classical_mlp(nd, epochs=epochs, patience=PATIENCE, init_seed=seed, **kw)
	return pack(res, t0, va, info)


def run_classical(fd, g_tr, va):
	out = {}
	t0 = time.time()
	out["classical_xgb"] = pack(train_classical_xgb(fd, groups=g_tr), t0, va)
	t0 = time.time()
	out["classical_svm"] = pack(train_classical_svm(fd, score="decision", groups=g_tr), t0, va)
	t0 = time.time()
	out["classical_logreg"] = pack(train_classical_logreg(fd, groups=g_tr), t0, va)
	return out


def run_qk(fd, y_tr, g_tr, va):
	if SMOKE:   # a 30-sample kernel, only to exercise the code
		keep = np.concatenate([np.where(y_tr == 0)[0][:8], np.where(y_tr == 1)[0][:22]])
		fd = dict(fd, X_train_pca=fd["X_train_pca"][keep], y_train=y_tr[keep],
				  X_val_pca=fd["X_val_pca"][:12], y_val=fd["y_val"][:12])
		g_tr, va = g_tr[keep], va[:12]
	t0 = time.time()
	res = train_quantum_kernel(fd, tune_C=True, groups=g_tr, symmetric_fast=True)
	return {"quantum_kernel": pack(res, t0, va)}


# --------------------------------------------------------------------------- #
# Tasks
# --------------------------------------------------------------------------- #

def task_holdout(d, pool, test, parts):
	fd = features(d, pool, test)
	y_tr, g_tr = d["y"][pool], d["patient"][pool]
	what = parts[1]
	if what == "neural":
		s = int(parts[2][1:])
		seed = D.holdout_seed(s)
		return {"quantum_vqc": run_vqc(fd, y_tr, g_tr, test, seed, EPOCHS, True),
				"classical_mlp": run_mlp(fd, y_tr, g_tr, test, seed, EPOCHS, True)}
	if what == "classical":
		return run_classical(fd, g_tr, test)
	if what == "qk":
		return run_qk(fd, y_tr, g_tr, test)
	raise ValueError(what)


def task_cv(d, pool, parts):
	r, k, what = int(parts[1][1:]), int(parts[2][1:]), parts[3]
	tr, va = D.cv_folds(d, pool, r)[k]
	fd = features(d, tr, va)
	y_tr, g_tr = d["y"][tr], d["patient"][tr]
	seed = D.cv_seed(r, k)
	if what == "vqc":
		return {"quantum_vqc": run_vqc(fd, y_tr, g_tr, va, seed, EPOCHS, True)}
	if what == "other":
		out = {"classical_mlp": run_mlp(fd, y_tr, g_tr, va, seed, EPOCHS, True)}
		out.update(run_classical(fd, g_tr, va))
		return out
	if what == "qk":
		return run_qk(fd, y_tr, g_tr, va)
	raise ValueError(what)


def curve_train_idx(d, pool, fi, p):
	frac = FRACTIONS[fi]
	rng = np.random.RandomState(D.SEED + 7 + 1000 * fi + p)
	return pool[D.stratified_fraction(d["y"][pool], frac, rng)]


def task_curve(d, pool, test, parts):
	fi, p, what = int(parts[1][1:]), int(parts[2][1:]), parts[3]
	tr = curve_train_idx(d, pool, fi, p)
	fd = features(d, tr, test)
	y_tr, g_tr = d["y"][tr], d["patient"][tr]
	seed = D.curve_seed(fi, p)
	info = {"fraction": FRACTIONS[fi], "n_train": int(len(tr)),
			"train_controls": int((y_tr == 0).sum())}
	if what == "vqc":
		out = {"quantum_vqc": run_vqc(fd, y_tr, g_tr, test, seed, CURVE_EPOCHS, False)}
	elif what == "other":
		out = {"classical_mlp": run_mlp(fd, y_tr, g_tr, test, seed, CURVE_EPOCHS, False)}
		out.update(run_classical(fd, g_tr, test))
	elif what == "qk":
		if FRACTIONS[fi] < QK_MIN_FRACTION:
			raise ValueError("the quantum kernel is run from 30% of the data upwards")
		out = run_qk(fd, y_tr, g_tr, test)
	else:
		raise ValueError(what)
	for v in out.values():
		v.update(info)
	return out


def task_eff(d, pool, test, parts):
	n, s = int(parts[1][1:]), int(parts[2][1:])
	sub_seed = int(np.random.RandomState(D.SEED).randint(0, 10**6, size=EFF_SUBSAMPLES)[s])
	rel = stratified_subsample(d["y"][pool], n_per_class=n, rng=np.random.RandomState(sub_seed))
	tr = pool[rel]
	fd = features(d, tr, test)
	y_tr, g_tr = d["y"][tr], d["patient"][tr]
	out = run_classical(fd, g_tr, test)
	out["classical_mlp"] = run_mlp(fd, y_tr, g_tr, test, 0, EFF_EPOCHS, False)
	out["quantum_vqc"] = [run_vqc(fd, y_tr, g_tr, test, i, EFF_EPOCHS, False)
						  for i in range(EFF_VQC_INITS)]
	info = {"n_per_class": n, "subsample": s, "subsample_seed": sub_seed}
	for v in out.values():
		for item in (v if isinstance(v, list) else [v]):
			item.update(info)
	return out


def task_abl(d, pool, parts):
	enc, r, k = parts[1], int(parts[2][1:]), int(parts[3][1:])
	tr, va = D.cv_folds(d, pool, r)[k]
	fd = features(d, tr, va)
	y_tr, g_tr = d["y"][tr], d["patient"][tr]
	# The inner early-stopping split uses the fold's reference seed, so that
	# every encoding of a fold stops on the same patients.
	nd, kw, info = neural_inputs(fd, y_tr, g_tr, D.cv_seed(r, k), True)
	seed = D.cv_seed(r, k, D.ABLATION_ARMS[enc])
	t0 = time.time()
	res = train_encoding_vqc(nd, encoding=enc, epochs=EPOCHS, patience=PATIENCE,
							 init_seed=seed, **kw)
	return {enc: pack(res, t0, va, info)}


def task_prepare(d, pool, test, out_dir):
	splits = {"pool": pool.tolist(), "test": test.tolist(), "cv": {}}
	for r in range(5):
		splits["cv"][r] = [va.tolist() for _, va in D.cv_folds(d, pool, r)]
	ann = {k: d[k].tolist() for k in ("sample_id", "title", "tissue", "patient", "y")}
	with open(out_dir / "splits.json", "w") as f:
		json.dump({"description": D.describe(d), "splits": splits, "samples": ann}, f, indent=1)
	return {"description": D.describe(d)}


# --------------------------------------------------------------------------- #

def part_path(out_dir: Path, task: str) -> Path:
	return out_dir / "parts" / (task.replace(":", "_") + ".json")


def main(argv=None):
	ap = argparse.ArgumentParser()
	ap.add_argument("--task", required=True)
	ap.add_argument("--out", required=True)
	args = ap.parse_args(argv)
	out_dir = Path(args.out)
	(out_dir / "parts").mkdir(parents=True, exist_ok=True)

	seed_everything(D.SEED)
	t_start = time.time()
	d = D.load(cache_path=out_dir / "cache" / "data_v11.npz")
	pool, test = D.holdout_split(d)
	parts = args.task.split(":")
	kind = parts[0]
	try:
		if kind == "prepare":
			result = task_prepare(d, pool, test, out_dir)
		elif kind == "holdout":
			result = task_holdout(d, pool, test, parts)
		elif kind == "cv":
			result = task_cv(d, pool, parts)
		elif kind == "curve":
			result = task_curve(d, pool, test, parts)
		elif kind == "eff":
			result = task_eff(d, pool, test, parts)
		elif kind == "abl":
			result = task_abl(d, pool, parts)
		else:
			raise ValueError(f"unknown task {args.task}")
	except Exception:
		traceback.print_exc()
		return 1

	import pennylane, sklearn, torch, xgboost  # noqa: E401
	record = {
		"task": args.task, "smoke": SMOKE, "runtime_s": time.time() - t_start,
		"versions": {"python": platform.python_version(), "numpy": np.__version__,
					 "torch": torch.__version__, "pennylane": pennylane.__version__,
					 "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__},
		"threads": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
												   "LOKY_MAX_CPU_COUNT")},
		"result": result,
	}
	path = part_path(out_dir, args.task)
	tmp = path.with_suffix(".tmp")
	with open(tmp, "w") as f:
		json.dump(record, f)
	os.replace(tmp, path)
	print(f"[v11] {args.task} done in {record['runtime_s']:.0f} s -> {path.name}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
