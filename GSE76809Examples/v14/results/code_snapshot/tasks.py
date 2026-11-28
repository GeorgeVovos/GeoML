"""Run one task of v14 and write its result file.

v14 runs what a second review of the thesis (November 2026) left open because
it needs a computation. It changes no file of v06 to v13 and uses the data,
splits, seeds and model code of the reported run (v11).

  prepare                  the expression values before stage 3, as a cache
  check:stages             stages 3 to 6 as written in stages.py against the
                           matrix of v11; the search and the neural path of
                           v14 against stored results of v13
  check:noise              the two noise simulators against PennyLane
  cost:kernel              the kernel arm of the final training run from
                           state vectors, with the training states prepared
                           twice (v13) and once

  outer:r{r}:k{k}:{vqc|other|qk}             the task cv:... of v11 and
  outer:holdout:{neural:s{s}|classical|qk}   the task holdout:... of v11 with
                           stages 3 to 6 fitted on the training part of the
                           split; everything else as in v11
  full:...                 the same tasks with every stage, 3 to 6 and 8 to
                           11, fitted inside the inner splits as well

  abl:{encoding}:r{r}:k{k}       the encoding ablation of v11,
  ctl:{name}:r{r}:k{k}           the two control models of v12,
  sens:...                       the run without the follow-up biopsies of v12,
  curve:f{i}:p{p}:{vqc|other|qk} the learning curve of v11 and
  eff:n{n}:s{s}                  its sample-efficiency sweep, all with every
                                 stage fitted as in full:...

  noise:vqc:r{r}:k{k}, noise:vqc:holdout:s{s}   the classifier and
  noise:qk:r{r}:k{k}, noise:qk:holdout          the kernel of the reported run
                           with gate noise, readout errors and shots (noise.py)
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS))

import stages as S  # noqa: E402  (puts v13 and v11 on the path and loads their code)

N, R11, D = S.N, S.R11, S.D
sys.path.insert(0, str(S._ROOT / "v12"))
import controls  # noqa: E402  (v12: the two control models)
import followup  # noqa: E402  (v12: the follow-up biopsies)

V11_RESULTS = S.V11_RESULTS
V13_RESULTS = S._ROOT / "v13" / "results"
TOL = 1e-9


def stored(results: Path, task: str) -> dict:
	return json.loads(R11.part_path(results, task).read_text())["result"]


# --------------------------------------------------------------------------- #
# Models with every stage fitted inside the inner splits
# --------------------------------------------------------------------------- #

def tuned(train, raw, d2, tr, va, **kwargs):
	"""A tuned model: the search scores every setting on inner folds whose
	stages are fitted on the inner training part; the chosen setting is fitted
	on the features of the whole training part."""
	fd = R11.features(d2, tr, va)
	t0 = time.time()
	with S.searching(raw["X"][tr]):
		res = train(fd, groups=d2["patient"][tr], **kwargs)
		search = S.Search.last
	return R11.pack(res, t0, va, {"inner_auc": search["inner_auc"],
								  "settings_without_score": search["settings_without_score"]})


def classical(raw, d2, tr, va):
	return {"classical_xgb": tuned(R11.train_classical_xgb, raw, d2, tr, va),
			"classical_svm": tuned(R11.train_classical_svm, raw, d2, tr, va, score="decision"),
			"classical_logreg": tuned(R11.train_classical_logreg, raw, d2, tr, va)}


def kernel(raw, d2, tr, va):
	return {"quantum_kernel": tuned(R11.train_quantum_kernel, raw, d2, tr, va, tune_C=True, symmetric_fast=True)}


def neural(train, raw, d, tr, va, seed, epochs, early, cache, **kwargs):
	nd, kw, info = S.neural_inputs(raw, d, tr, va, seed, early, cache)
	t0 = time.time()
	res = train(nd, epochs=epochs, patience=R11.PATIENCE, init_seed=seed, **kwargs, **kw)
	return res, R11.pack(res, t0, va, info)


def vqc(raw, d, tr, va, seed, epochs, early, cache):
	return neural(R11.train_quantum_vqc, raw, d, tr, va, seed, epochs, early, cache)[1]


def mlp(raw, d, tr, va, seed, epochs, early, cache):
	return neural(R11.train_classical_mlp, raw, d, tr, va, seed, epochs, early, cache)[1]


# --------------------------------------------------------------------------- #
# The main experiment
# --------------------------------------------------------------------------- #

def split_of(d, pool, test, parts, drop=None):
	if parts[0] == "holdout":
		tr, va, what = pool, test, parts[1]
		seed = D.holdout_seed(int(parts[2][1:])) if what == "neural" else None
	else:
		r, k, what = int(parts[0][1:]), int(parts[1][1:]), parts[2]
		tr, va = D.cv_folds(d, pool, r)[k]
		seed = D.cv_seed(r, k)
	if drop is not None:
		tr, va = tr[~drop[tr]], va[~drop[va]]
	return tr, va, seed, what


def task_main(mode, raw, d, pool, test, parts, drop=None):
	tr, va, seed, what = split_of(d, pool, test, parts, drop)
	cache = {}
	d2 = S.with_stages(raw, d, tr, cache)              # stages 3 to 6 fitted on the training part
	out = {"_stages": S.stage_report(raw, d, d2, tr, va)}
	E = R11.EPOCHS
	if mode == "outer":                                # from here on the code of v11
		fd = R11.features(d2, tr, va)
		y_tr, g_tr = d["y"][tr], d["patient"][tr]
		with S.plain():
			if what in ("vqc", "neural"):
				out["quantum_vqc"] = R11.run_vqc(fd, y_tr, g_tr, va, seed, E, True)
			if what in ("other", "neural"):
				out["classical_mlp"] = R11.run_mlp(fd, y_tr, g_tr, va, seed, E, True)
			if what in ("other", "classical"):
				out.update(R11.run_classical(fd, g_tr, va))
			if what == "qk":
				out.update(R11.run_qk(fd, y_tr, g_tr, va))
	else:
		if what in ("vqc", "neural"):
			out["quantum_vqc"] = vqc(raw, d, tr, va, seed, E, True, cache)
		if what in ("other", "neural"):
			out["classical_mlp"] = mlp(raw, d, tr, va, seed, E, True, cache)
		if what in ("other", "classical"):
			out.update(classical(raw, d2, tr, va))
		if what == "qk":
			out.update(kernel(raw, d2, tr, va))
	assert len(out) > 1, f"unknown task part {what}"
	return out


# --------------------------------------------------------------------------- #
# The other experiments, with every stage inside the inner splits
# --------------------------------------------------------------------------- #

def task_abl(raw, d, pool, parts):
	enc, r, k = parts[1], int(parts[2][1:]), int(parts[3][1:])
	tr, va = D.cv_folds(d, pool, r)[k]
	# As in v11: the inner split uses the fold's reference seed, so that every
	# encoding of a fold stops on the same patients and has the same features.
	nd, kw, info = S.neural_inputs(raw, d, tr, va, D.cv_seed(r, k), True)
	seed = D.cv_seed(r, k, D.ABLATION_ARMS[enc])
	t0 = time.time()
	res = R11.train_encoding_vqc(nd, encoding=enc, epochs=R11.EPOCHS, patience=R11.PATIENCE,
								 init_seed=seed, **kw)
	return {enc: R11.pack(res, t0, va, info)}


def task_ctl(raw, d, pool, parts):
	name, r, k = parts[1], int(parts[2][1:]), int(parts[3][1:])
	tr, va = D.cv_folds(d, pool, r)[k]
	seed = D.cv_seed(r, k)
	nd, kw, info = S.neural_inputs(raw, d, tr, va, seed, True)
	t0 = time.time()
	res = controls.train(name, nd, epochs=R11.EPOCHS, patience=R11.PATIENCE, init_seed=seed, **kw)
	if "bloch_length" in res:
		info["bloch_length"] = res["bloch_length"]
	return {name: R11.pack(res, t0, va, info)}


def task_curve(raw, d, pool, test, parts):
	fi, p, what = int(parts[1][1:]), int(parts[2][1:]), parts[3]
	tr = R11.curve_train_idx(d, pool, fi, p)
	seed, cache, E = D.curve_seed(fi, p), {}, R11.CURVE_EPOCHS
	d2 = S.with_stages(raw, d, tr, cache)
	info = {"fraction": R11.FRACTIONS[fi], "n_train": int(len(tr)),
			"train_controls": int((d["y"][tr] == 0).sum())}
	if what == "vqc":
		out = {"quantum_vqc": vqc(raw, d, tr, test, seed, E, False, cache)}
	elif what == "other":
		out = {"classical_mlp": mlp(raw, d, tr, test, seed, E, False, cache)}
		out.update(classical(raw, d2, tr, test))
	elif what == "qk":
		if R11.FRACTIONS[fi] < R11.QK_MIN_FRACTION:
			raise ValueError("the quantum kernel is run from 30% of the data upwards")
		out = kernel(raw, d2, tr, test)
	else:
		raise ValueError(what)
	for v in out.values():
		v.update(info)
	out["_stages"] = S.stage_report(raw, d, d2, tr, test)
	return out


def task_eff(raw, d, pool, test, parts):
	n, s = int(parts[1][1:]), int(parts[2][1:])
	sub_seed = int(np.random.RandomState(D.SEED).randint(0, 10**6, size=R11.EFF_SUBSAMPLES)[s])
	rel = R11.stratified_subsample(d["y"][pool], n_per_class=n, rng=np.random.RandomState(sub_seed))
	tr = pool[rel]
	cache, E = {}, R11.EFF_EPOCHS
	d2 = S.with_stages(raw, d, tr, cache)
	out = classical(raw, d2, tr, test)
	out["classical_mlp"] = mlp(raw, d, tr, test, 0, E, False, cache)
	out["quantum_vqc"] = [vqc(raw, d, tr, test, i, E, False, cache) for i in range(R11.EFF_VQC_INITS)]
	info = {"n_per_class": n, "subsample": s, "subsample_seed": sub_seed}
	for v in out.values():
		for item in (v if isinstance(v, list) else [v]):
			item.update(info)
	out["_stages"] = S.stage_report(raw, d, d2, tr, test)
	return out


# --------------------------------------------------------------------------- #
# Checks and the cost of the kernel
# --------------------------------------------------------------------------- #

def check_stages(raw, d, pool, test):
	"""1. Stages 3 to 6 of stages.py, fitted on all samples, give the matrix of v11.
	2. The search of v14 with stages 8 to 11 alone gives the settings and the
	   inner scores that v13 stored.
	3. The neural path of v14 with stages 3 to 6 fitted on all samples gives
	   the scores that v13 stored for the twin network.
	4. The kernel with every state prepared once is the kernel of v13."""
	g = S.GlobalStages().fit(raw["X"])
	Z = g.transform(raw["X"])
	out = {"probes_with_a_value": int(raw["X"].shape[1]), "share_of_values_missing": float(np.isnan(raw["X"]).mean()),
		   "matrix_of_v11_reproduced": bool(np.array_equal(Z, d["X"])
											and np.array_equal(raw["probe_ids"][g.columns_], d["probe_ids"]))}
	assert out["matrix_of_v11_reproduced"], "stages 3 to 6 of v14 do not give the matrix of the reported run"
	if R11.SMOKE:
		return out
	checked = []
	for r, k in ((0, 0), (3, 2)):
		tr, va = D.cv_folds(d, pool, r)[k]
		fd = R11.features(d, tr, va)
		g_tr = d["patient"][tr]
		old = dict(stored(V13_RESULTS, f"nest:r{r}:k{k}:other"), **stored(V13_RESULTS, f"nest:r{r}:k{k}:qk"))
		runs = {"classical_xgb": (R11.train_classical_xgb, {}), "classical_svm": (R11.train_classical_svm, {"score": "decision"}),
				"classical_logreg": (R11.train_classical_logreg, {}),
				"quantum_kernel": (R11.train_quantum_kernel, {"tune_C": True, "symmetric_fast": True})}
		for m, (train, kw) in runs.items():
			with S.searching(d["X"][tr], glob=False):
				res = train(fd, groups=g_tr, **kw)
				search = S.Search.last
			diff = float(np.abs(np.ravel(res["predictions"]) - np.asarray(old[m]["scores"])).max())
			ok = (res["best_params"] == old[m]["best_params"] and abs(search["inner_auc"] - old[m]["inner_auc"]) < 1e-12
				  and diff < TOL)
			assert ok, f"{m}, r{r}k{k}: the search of v14 does not reproduce v13"
			checked.append(f"r{r}k{k}:{m}")
		all_rows = S.with_stages(raw, d, np.arange(len(d["y"])))
		seed = D.cv_seed(r, k)
		nd, kw, _ = N.neural_inputs(all_rows, tr, va, seed, nested=True)
		res = R11.train_classical_mlp(nd, epochs=R11.EPOCHS, patience=R11.PATIENCE, init_seed=seed, **kw)
		assert [float(v) for v in np.ravel(res["predictions"])] == old["classical_mlp"]["scores"], \
			"the neural path of v14 does not reproduce v13"
		checked.append(f"r{r}k{k}:classical_mlp")
	out["reproduced_from_v13"] = checked
	X = R11.features(d, pool, test)["X_train_pca"][:40]
	out["kernel_once_against_v13"] = float(np.abs(S.States().kernel(X, X, symmetric=True)
												   - N.kernel_from_states(X, X, symmetric=True)).max())
	assert out["kernel_once_against_v13"] == 0.0
	return out


def kernel_cost(d, pool, test, repeats=5):
	"""The kernel arm of the final training run of v11 from state vectors:
	as v13 timed it, with the training states prepared for each of the two
	matrices, and with every state prepared once. Alternating, ``repeats``
	times each; the scores must be those of v11."""
	import model_quantum_kernel as QK
	fd = R11.features(d, pool, test)
	g_tr = d["patient"][pool]
	X_tr, X_va = fd["X_train_pca"], fd["X_val_pca"]
	ref = stored(V11_RESULTS, "holdout:qk")["quantum_kernel"] if not R11.SMOKE else None
	if R11.SMOKE:
		repeats = 1
	N.feature_states(X_tr[:2])                              # first call: set-up
	out = {"n_train": int(len(X_tr)), "n_test": int(len(X_va)), "repeats": repeats, "twice": {}, "once": {}}
	rows = {"twice": [], "once": []}
	for _ in range(repeats):
		for name in ("twice", "once"):
			states = S.States()
			fn = N.kernel_from_states if name == "twice" else states.kernel
			t0 = time.perf_counter()
			K_tr = fn(X_tr, X_tr, symmetric=True)
			K_va = fn(X_va, X_tr)
			t_matrices = time.perf_counter() - t0
			saved = QK.compute_kernel_matrix
			QK.compute_kernel_matrix = fn if name == "twice" else S.States().kernel
			try:
				t0 = time.perf_counter()
				res = R11.train_quantum_kernel(fd, tune_C=True, groups=g_tr, symmetric_fast=True)
				t_arm = time.perf_counter() - t0
			finally:
				QK.compute_kernel_matrix = saved
			if ref is not None:
				diff = float(np.abs(np.ravel(res["predictions"]) - np.asarray(ref["scores"])).max())
				assert res["best_params"] == ref["best_params"] and diff < TOL, "the kernel arm does not reproduce v11"
				out[name]["max_score_difference"] = diff
			rows[name].append((t_matrices, t_arm))
			out[name]["state_preparations"] = (2 * len(X_tr) + len(X_va)) if name == "twice" else states.prepared
			out[name]["auc"] = float(res["auc_roc"])
	for name, v in rows.items():
		v = np.array(v)
		out[name].update({"seconds_matrices": [float(x) for x in v[:, 0]], "seconds_arm": [float(x) for x in v[:, 1]],
						  "median_seconds_matrices": float(np.median(v[:, 0])),
						  "median_seconds_arm": float(np.median(v[:, 1]))})
	t0 = time.perf_counter()
	with N.searching("plain"):
		R11.train_classical_svm(fd, score="decision", groups=g_tr)
	out["classical_twin_seconds"] = time.perf_counter() - t0
	if ref is not None:
		out["reported_run_seconds"] = ref["time_s"]
	return out


# --------------------------------------------------------------------------- #

def task_noise(d, pool, test, parts):
	import noise
	model, rest = parts[1], parts[2:]
	if rest[0] == "holdout":
		tr, va, split_id = pool, test, 100 + (int(rest[1][1:]) if len(rest) > 1 else 0)
		seed = D.holdout_seed(int(rest[1][1:])) if len(rest) > 1 else None
		old = "holdout:qk"
	else:
		r, k = int(rest[0][1:]), int(rest[1][1:])
		tr, va = D.cv_folds(d, pool, r)[k]
		split_id, seed, old = 5 * r + k, D.cv_seed(r, k), f"cv:r{r}:k{k}:qk"
	if model == "vqc":
		return noise.vqc_run(d, tr, va, seed, split_id)
	if model == "qk":
		ref = stored(V11_RESULTS, old)["quantum_kernel"] if not R11.SMOKE else None
		return noise.kernel_run(d, tr, va, split_id, ref)
	raise ValueError(model)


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
	needs_raw = parts[0] not in ("noise", "cost") and args.task != "check:noise"
	try:
		raw = S.load_raw(d, _THIS / "results" / "cache" / "raw_v14.npz") if needs_raw else None
		if args.task == "prepare":
			result = {"samples": int(raw["X"].shape[0]), "probes_with_a_value": int(raw["X"].shape[1])}
		elif args.task == "check:stages":
			result = check_stages(raw, d, pool, test)
		elif args.task == "check:noise":
			import noise
			result = noise.check(d, pool, test)
		elif args.task == "cost:kernel":
			result = kernel_cost(d, pool, test)
		elif parts[0] in ("outer", "full"):
			result = task_main(parts[0], raw, d, pool, test, parts[1:])
		elif parts[0] == "sens":
			result = task_main("full", raw, d, pool, test, parts[1:], drop=followup.mask(d["title"], d["y"], d["tissue"]))
		elif parts[0] == "abl":
			result = task_abl(raw, d, pool, parts)
		elif parts[0] == "ctl":
			result = task_ctl(raw, d, pool, parts)
		elif parts[0] == "curve":
			result = task_curve(raw, d, pool, test, parts)
		elif parts[0] == "eff":
			result = task_eff(raw, d, pool, test, parts)
		elif parts[0] == "noise":
			result = task_noise(d, pool, test, parts)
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
		"stages": result.pop("_stages", None),
		"result": result,
	}
	path = part_path(out_dir, args.task)
	tmp = path.with_suffix(".tmp")
	with open(tmp, "w") as f:
		json.dump(record, f)
	os.replace(tmp, path)
	print(f"[v14] {args.task} done in {record['runtime_s']:.0f} s -> {path.name}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
