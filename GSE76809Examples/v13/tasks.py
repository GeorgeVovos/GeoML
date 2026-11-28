"""Run one task of v13 and write its result file.

v13 answers four points of a review of the thesis (November 2026) on the run
of v11. It changes no file of v06 to v12 and uses the data, splits, seeds and
model code of v11.

  nest:r{r}:k{k}:{vqc|other|qk}             the task cv:... of v11 and
  nest:holdout:{neural:s{s}|classical|qk}   the task holdout:... of v11, with
                           stages 8 to 11 fitted inside the inner splits
                           (nested.py). Every task but the classifier's also
                           runs the search of v11 and checks that it returns
                           the stored scores.
  cost:kernel              the quantum kernel from state vectors (cost.py)
  cost:vqc                 an epoch of the classifier, per sample and per batch
  readout                  what the 12 single-qubit observables measure
  check:stages             stages 8 to 11 as written in nested.py against the
                           features of v11, on all 26 training parts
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

import nested as N  # noqa: E402  (puts v11 on the path and loads its task runner)

R11, D = N.R11, N.D
V11_RESULTS = N._ROOT / "v11" / "results"
TOL = 1e-9          # kernel scores: state vectors against the circuits of the reported run


def v11_result(task: str) -> dict:
	return json.loads(R11.part_path(V11_RESULTS, task).read_text())["result"]


def same_scores(res, stored, exact=True):
	a, b = np.ravel(res["predictions"]), np.asarray(stored["scores"])
	return bool(np.array_equal(a, b)) if exact else bool(np.abs(a - b).max() < TOL)


# --------------------------------------------------------------------------- #

def run_neural(train, d, tr, va, seed, nested):
	nd, kw, info = N.neural_inputs(d, tr, va, seed, nested)
	t0 = time.time()
	res = train(nd, epochs=R11.EPOCHS, patience=R11.PATIENCE, init_seed=seed, **kw)
	return R11.pack(res, t0, va, info)


def run_tuned(name, train, d, tr, va, stored, exact=True, **kwargs):
	"""A tuned model twice: with the search of v11 (must reproduce the stored
	scores) and with stages 8 to 11 inside the inner folds."""
	fd = R11.features(d, tr, va)
	g_tr = d["patient"][tr]
	with N.searching("plain"):
		plain = train(fd, groups=g_tr, **kwargs)
		plain_search = N.Search.last
	t0 = time.time()
	with N.searching("nested", raw=d["X"][tr]):
		res = train(fd, groups=g_tr, **kwargs)
		search = N.Search.last
	out = R11.pack(res, t0, va)
	out.update({"inner_auc": search["inner_auc"], "plain_inner_auc": plain_search["inner_auc"],
				"plain_best_params": plain["best_params"],
				"same_setting": bool(res["best_params"] == plain["best_params"])})
	if not R11.SMOKE:
		ok = plain["best_params"] == stored["best_params"] and same_scores(plain, stored, exact)
		assert ok, f"{name}: the search of v11 through v13 does not reproduce the reported run"
		out["plain_reproduces_v11"] = True
		if out["same_setting"]:
			assert same_scores(res, stored, exact), f"{name}: same setting, other scores"
	return out


def classical(d, tr, va, stored):
	return {
		"classical_xgb": run_tuned("xgb", R11.train_classical_xgb, d, tr, va, stored.get("classical_xgb")),
		"classical_svm": run_tuned("svm", R11.train_classical_svm, d, tr, va, stored.get("classical_svm"), score="decision"),
		"classical_logreg": run_tuned("logreg", R11.train_classical_logreg, d, tr, va, stored.get("classical_logreg")),
	}


def kernel(d, tr, va, stored):
	return {"quantum_kernel": run_tuned("kernel", R11.train_quantum_kernel, d, tr, va, stored.get("quantum_kernel"),
										exact=False, tune_C=True, symmetric_fast=True)}


def twin(d, tr, va, seed, stored):
	"""The classical twin: once as in v11 (check of the neural path of v13),
	once nested."""
	out = run_neural(R11.train_classical_mlp, d, tr, va, seed, nested=True)
	if not R11.SMOKE:
		plain = run_neural(R11.train_classical_mlp, d, tr, va, seed, nested=False)
		assert plain["scores"] == stored["scores"], "the neural path of v13 does not reproduce the reported run"
		out["plain_reproduces_v11"] = True
	return out


def task_nest(d, pool, test, parts):
	if parts[1] == "holdout":
		tr, va, what = pool, test, parts[2]
		if what == "neural":
			s = int(parts[3][1:])
			seed = D.holdout_seed(s)
			stored = v11_result(f"holdout:neural:s{s}") if not R11.SMOKE else {}
			return {"quantum_vqc": run_neural(R11.train_quantum_vqc, d, tr, va, seed, nested=True),
					"classical_mlp": twin(d, tr, va, seed, stored.get("classical_mlp"))}
		stored = v11_result(f"holdout:{what}") if not R11.SMOKE else {}
	else:
		r, k, what = int(parts[1][1:]), int(parts[2][1:]), parts[3]
		tr, va = D.cv_folds(d, pool, r)[k]
		seed = D.cv_seed(r, k)
		stored = v11_result(f"cv:r{r}:k{k}:{what}") if not R11.SMOKE else {}
		if what == "vqc":
			return {"quantum_vqc": run_neural(R11.train_quantum_vqc, d, tr, va, seed, nested=True)}
		if what == "other":
			out = {"classical_mlp": twin(d, tr, va, seed, stored.get("classical_mlp"))}
			out["classical_mlp"]["shared_probes"] = N.shared_probes(d, tr, seed)
			out.update(classical(d, tr, va, stored))
			return out
	if what == "classical":
		return classical(d, tr, va, stored)
	if what == "qk":
		return kernel(d, tr, va, stored)
	raise ValueError(what)


def check_stages(d, pool, test):
	"""nested.FoldStages, fitted on the training part of the final training run
	and of each of the 25 splits, against the features that v11 builds there."""
	splits = [(pool, test)] + [D.cv_folds(d, pool, r)[k] for r in range(5) for k in range(5)]
	worst = 0.0
	for tr, va in splits:
		fd = R11.features(d, tr, va)
		for kind, a, b in (("std", "X_train", "X_val"), ("pca", "X_train_pca", "X_val_pca")):
			s = N.FoldStages(kind).fit(d["X"][tr], d["y"][tr])
			worst = max(worst, float(np.abs(s.transform(d["X"][tr]) - fd[a]).max()),
						float(np.abs(s.transform(d["X"][va]) - fd[b]).max()))
	assert worst < 1e-12, "the stages of v13 do not reproduce the features of the reported run"
	return {"splits": len(splits), "max_difference": worst}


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
		if parts[0] == "nest":
			result = task_nest(d, pool, test, parts)
		elif args.task == "cost:kernel":
			import cost
			result = cost.kernel_cost(d, pool, test)
		elif args.task == "cost:vqc":
			import cost
			result = cost.vqc_cost(d, pool, test)
		elif args.task == "readout":
			import cost
			result = cost.readout()
		elif args.task == "check:stages":
			result = check_stages(d, pool, test)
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
	print(f"[v13] {args.task} done in {record['runtime_s']:.0f} s -> {path.name}")
	return 0


if __name__ == "__main__":
	sys.exit(main())
