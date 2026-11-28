"""Run one task of v12 and write its result file.

v12 adds controls and diagnostics to the run of v11 (the corrected protocol).
It changes no file of v06 to v11 and uses their data, splits, seeds and
training code.

  ctl:{name}:r{r}:k{k}   a control model (controls.py) on fold k of repeat r
  kernel:r{r}:k{k}       the Gram matrix of the quantum kernel on that fold:
  kernel:holdout           statistics and spectrum, with the classical RBF
                           kernel of the same split for comparison, and the
                           quantum kernel of the same samples with the inputs
                           in [0, pi], the interval of the original protocol
  probes                 the 16 probes selected in the held-out run and in
                           each of the 25 splits
  sens:r{r}:k{k}:{vqc|other|qk}             the task cv:... of v11, and
  sens:holdout:{neural:s{s}|classical|qk}   the task holdout:... of v11, with
                           the follow-up biopsies of the mycophenolate study
                           removed from both sides of the split (the samples
                           that can have been taken under that treatment)

The kernel matrix is computed from the state vectors of the feature map,
K[i, j] = |<phi(x_i)|phi(x_j)>|^2, which is the quantity that v06's
compute-uncompute circuit returns. Each task checks 300 entries against that
circuit and refits the support-vector machine of the reported run on the
matrix: the scores must be those stored by v11.
"""

from __future__ import annotations

import argparse
import gzip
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

import controls  # noqa: E402  (puts v11 on the path and loads its task runner)
import followup  # noqa: E402
from controls import R11  # noqa: E402

D = R11.D
V11_RESULTS = _ROOT / "v11" / "results"
N_CHECK = 300 if not R11.SMOKE else 20


def v11_result(task: str) -> dict:
	return json.loads(R11.part_path(V11_RESULTS, task).read_text())["result"]


# --------------------------------------------------------------------------- #
# Control models
# --------------------------------------------------------------------------- #

def task_ctl(d, pool, parts):
	name, r, k = parts[1], int(parts[2][1:]), int(parts[3][1:])
	tr, va = D.cv_folds(d, pool, r)[k]
	fd = R11.features(d, tr, va)
	y_tr, g_tr = d["y"][tr], d["patient"][tr]
	# The seed of the reference model on this split: the same early-stopping
	# split and, for the circuit variants, the same initial weights.
	seed = D.cv_seed(r, k)
	nd, kw, info = R11.neural_inputs(fd, y_tr, g_tr, seed, True)
	t0 = time.time()
	res = controls.train(name, nd, epochs=R11.EPOCHS, patience=R11.PATIENCE,
						 init_seed=seed, **kw)
	if "bloch_length" in res:
		info["bloch_length"] = res["bloch_length"]
	return {name: R11.pack(res, t0, va, info)}


# --------------------------------------------------------------------------- #
# Kernel matrix
# --------------------------------------------------------------------------- #

def feature_states(X):
	"""State vector of v06's feature map for every row of X."""
	import pennylane as qml
	import model_quantum_kernel as QK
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


def matrix_stats(K, y):
	"""Off-diagonal entries and spectrum of a symmetric kernel matrix with unit diagonal."""
	n = len(K)
	iu = np.triu_indices(n, 1)
	off = K[iu]
	same = y[iu[0]] == y[iu[1]]
	both_cases = same & (y[iu[0]] == 1)
	both_controls = same & (y[iu[0]] == 0)
	ev = np.sort(np.linalg.eigvalsh(K))[::-1]
	share = np.cumsum(ev) / ev.sum()
	return {
		"n": int(n),
		"offdiag": {"mean": float(off.mean()), "sd": float(off.std(ddof=1)),
					"min": float(off.min()), "q05": float(np.quantile(off, 0.05)),
					"median": float(np.median(off)), "q95": float(np.quantile(off, 0.95)),
					"max": float(off.max()),
					"share_below_0.1": float((off < 0.1).mean()),
					"share_above_0.5": float((off > 0.5).mean())},
		"mean_case_case": float(off[both_cases].mean()),
		"mean_control_control": float(off[both_controls].mean()),
		"mean_case_control": float(off[~same].mean()),
		"largest_eigenvalue_share": float(ev[0] / ev.sum()),
		"participation_ratio": float(ev.sum() ** 2 / (ev ** 2).sum()),
		"n_eigenvalues_for_90": int(np.searchsorted(share, 0.90) + 1),
		"n_eigenvalues_for_99": int(np.searchsorted(share, 0.99) + 1),
		"smallest_eigenvalue": float(ev[-1]),
		"eigenvalues": [float(v) for v in ev],
	}


def task_kernel(d, pool, test, parts):
	import model_quantum_kernel as QK
	from sklearn.metrics import roc_auc_score
	from sklearn.metrics.pairwise import rbf_kernel
	from sklearn.svm import SVC

	if parts[1] == "holdout":
		tr, va, qk_task, svm_task = pool, test, "holdout:qk", "holdout:classical"
	else:
		r, k = int(parts[1][1:]), int(parts[2][1:])
		tr, va = D.cv_folds(d, pool, r)[k]
		qk_task, svm_task = f"cv:r{r}:k{k}:qk", f"cv:r{r}:k{k}:other"
	fd = R11.features(d, tr, va)
	X_tr, X_va, y_tr, y_va = fd["X_train_pca"], fd["X_val_pca"], d["y"][tr], d["y"][va]
	if R11.SMOKE:
		X_tr, y_tr, X_va, y_va = X_tr[:40], y_tr[:40], X_va[:12], y_va[:12]

	S_tr, S_va = feature_states(X_tr), feature_states(X_va)
	K_tr = np.abs(S_tr @ S_tr.conj().T) ** 2
	K_va = np.abs(S_va @ S_tr.conj().T) ** 2

	# 1. Entries against the circuit of the reported run.
	circuit = QK.create_feature_map_circuit()
	rng = np.random.RandomState(D.SEED)
	diffs = []
	for _ in range(2 * N_CHECK // 3):
		i, j = rng.randint(len(X_tr)), rng.randint(len(X_tr))
		diffs.append(abs(float(circuit(X_tr[i], X_tr[j])[0]) - K_tr[i, j]))
	for _ in range(N_CHECK - 2 * N_CHECK // 3):
		i, j = rng.randint(len(X_va)), rng.randint(len(X_tr))
		diffs.append(abs(float(circuit(X_va[i], X_tr[j])[0]) - K_va[i, j]))

	out = {"n_train": int(len(X_tr)), "n_val": int(len(X_va)),
		   "entries_checked": len(diffs), "max_entry_difference": float(max(diffs)),
		   "quantum": matrix_stats(K_tr, y_tr)}

	# The same training samples with the inputs in [0, pi], the interval of the
	# original protocol (v06 to v10). The scaling of stage 11 is linear, so the
	# inputs are those of the reported run times pi / PCA_RANGE. No model is
	# fitted on this matrix; it is a diagnostic of the feature map.
	if not R11.SMOKE:
		assert X_tr.min() >= 0.0 and abs(X_tr.max() - D.PCA_RANGE) < 1e-9, "inputs not in [0, PCA_RANGE]"
	S_pi = feature_states(X_tr * (np.pi / D.PCA_RANGE))
	out["quantum_original_interval"] = matrix_stats(np.abs(S_pi @ S_pi.conj().T) ** 2, y_tr)

	# 2. The support-vector machine of the reported run on this matrix.
	if not R11.SMOKE:
		stored = v11_result(qk_task)["quantum_kernel"]
		assert stored["idx"] == [int(i) for i in va], "the split is not the one of the reported run"
		C = stored["best_params"]["C"]
		svm = SVC(kernel="precomputed", C=C, class_weight="balanced",
				  probability=False, random_state=2026).fit(K_tr, y_tr)
		scores = svm.decision_function(K_va)
		out.update({"C": C, "auc_stored": stored["auc"],
					"auc_recomputed": float(roc_auc_score(y_va, scores)),
					"max_score_difference": float(np.abs(scores - np.asarray(stored["scores"])).max())})

		# 3. The classical twin's kernel with the width chosen in this split.
		gamma = v11_result(svm_task)["classical_svm"]["best_params"]["gamma"]
		g = (1.0 / (X_tr.shape[1] * X_tr.var()) if gamma == "scale"
			 else 1.0 / X_tr.shape[1] if gamma == "auto" else float(gamma))
		out["rbf"] = dict(matrix_stats(rbf_kernel(X_tr, X_tr, gamma=g), y_tr),
						  gamma_setting=gamma, gamma=float(g))
	return out


# --------------------------------------------------------------------------- #
# Selected probes
# --------------------------------------------------------------------------- #

def gene_annotation():
	"""Probe id -> (gene symbol, gene name) from the platform table of the SOFT file."""
	from preprocess_gse76809 import DATA_DIR
	path = DATA_DIR / "GSE76809_family.soft.gz"
	if not path.exists():
		return {}
	ann, inside, cols = {}, False, None
	with gzip.open(path, "rt", encoding="utf-8", errors="replace") as f:
		for line in f:
			if line.startswith("^PLATFORM"):
				inside = line.strip().endswith("GPL6480")
				cols = None
			elif inside and line.startswith("!platform_table_begin"):
				cols = next(f).rstrip("\n").split("\t")
			elif inside and line.startswith("!platform_table_end"):
				break
			elif inside and cols:
				row = dict(zip(cols, line.rstrip("\n").split("\t")))
				ann[row["ID"]] = (row.get("GENE_SYMBOL", ""), row.get("GENE_NAME", ""))
	return ann


def task_probes(d, pool, test):
	from sklearn.feature_selection import f_classif
	from sklearn.preprocessing import StandardScaler

	ann = gene_annotation()
	splits = [("holdout", pool, test)]
	for r in range(5):
		splits += [(f"r{r}k{k}", tr, va) for k, (tr, va) in enumerate(D.cv_folds(d, pool, r))]
	out = {"annotation_available": bool(ann), "splits": {}}
	for name, tr, va in splits:
		# Stage 8 as build_fold_features computes it.
		f, _ = f_classif(d["X"][tr], d["y"][tr])
		f = np.nan_to_num(f, nan=0.0)
		top = np.argsort(f)[::-1][:D.N_FEATURES]
		fd = R11.features(d, tr, va)
		same = bool(np.array_equal(StandardScaler().fit_transform(d["X"][tr][:, top]), fd["X_train"]))
		assert same, f"{name}: the probes are not those of the reported run"
		ids = [str(p) for p in d["probe_ids"][top]]
		out["splits"][name] = {
			"probes": ids, "f": [float(v) for v in f[top]],
			"genes": [ann.get(p, ("", ""))[0] for p in ids],
			"gene_names": [ann.get(p, ("", ""))[1] for p in ids],
			"n_train": int(len(tr)), "matches_reported_features": same,
		}
		if R11.SMOKE and len(out["splits"]) == 3:
			break
	return out


# --------------------------------------------------------------------------- #
# Without the follow-up biopsies
# --------------------------------------------------------------------------- #

def task_sens(d, pool, test, parts):
	"""A task of v11's main experiment on the same split, minus the follow-up biopsies.

	The code that runs is v11's: only the indices of the split are filtered.
	Stages 3 to 6 of the preprocessing stay as in v11 (fitted on all samples,
	without the labels).
	"""
	fu = followup.mask(d["title"], d["y"], d["tissue"])
	if parts[1] == "holdout":
		return R11.task_holdout(d, pool[~fu[pool]], test[~fu[test]], parts[1:])
	folds = D.cv_folds
	D.cv_folds = lambda d_, pool_, r: [(tr[~fu[tr]], va[~fu[va]]) for tr, va in folds(d_, pool_, r)]
	try:
		return R11.task_cv(d, pool, ["cv"] + parts[1:])
	finally:
		D.cv_folds = folds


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

	R11.seed_everything(D.SEED)
	t_start = time.time()
	d = D.load(cache_path=V11_RESULTS / "cache" / "data_v11.npz")
	pool, test = D.holdout_split(d)
	reported = json.loads((V11_RESULTS / "splits.json").read_text())["splits"]
	assert reported["pool"] == pool.tolist() and reported["test"] == test.tolist(), \
		"the held-out split is not the one of the reported run (scikit-learn version?)"
	parts = args.task.split(":")
	try:
		if parts[0] == "ctl":
			result = task_ctl(d, pool, parts)
		elif parts[0] == "kernel":
			result = task_kernel(d, pool, test, parts)
		elif parts[0] == "probes":
			result = task_probes(d, pool, test)
		elif parts[0] == "sens":
			result = task_sens(d, pool, test, parts)
		else:
			raise ValueError(f"unknown task {args.task}")
	except Exception:
		traceback.print_exc()
		return 1

	import pennylane, sklearn, torch, xgboost  # noqa: E401
	record = {
		"task": args.task, "smoke": R11.SMOKE, "runtime_s": time.time() - t_start,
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
	print(f"[v12] {args.task} done in {record['runtime_s']:.0f} s -> {path.name}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
