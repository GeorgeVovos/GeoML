"""Where does the drop from v06 to v11 come from? A 2x2 with the fast models.

Two of the corrections change the task itself:
  labels : the dissertation's 266 samples (no blood control) or v11's 280
  splits : per sample (as in v06) or per patient (v11)
The four combinations are run with the classical models and the MLP, on all
samples (no held-out set), 5 x 5 repeated CV stratified on label x tissue.
Everything else is v11's protocol: descending probes, the SVM ranked by its
decision function, the MLP stopped on an inner split and restored. In the
per-sample cells the inner tuning folds and the inner split are per sample
too, as they were in v06. The VQC and the quantum kernel are too slow for
this check. The preprocessed matrix is v11's (fitted on 280 samples) in all
four cells, so that only the labels and the splits differ.

  python decompose_fast.py --out results     -> results/decomposition.json
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS))
from run_task import features  # noqa: E402  (also sets up sys.path)
import data_v11 as D  # noqa: E402
from preprocess_gse76809 import DATA_DIR, assign_labels  # noqa: E402
from model_classical_mlp import train_classical_mlp  # noqa: E402
from model_classical_svm import train_classical_svm  # noqa: E402
from model_classical_xgb import train_classical_xgb  # noqa: E402
from shared.model_classical_logreg import train_classical_logreg  # noqa: E402

MODELS = ["classical_xgb", "classical_svm", "classical_logreg", "classical_mlp"]
N_REPEATS = 5


def inner_split_any(y, groups, seed, by_patient):
	if by_patient:
		return D.inner_split(y, groups, seed)
	skf = StratifiedKFold(5, shuffle=True, random_state=seed)
	fit, stop = next(skf.split(np.zeros(len(y)), y))
	return np.sort(fit), np.sort(stop)


def run_fold(d, tr, va, seed, by_patient):
	fd = features(d, tr, va)
	y_tr = d["y"][tr]
	g = d["patient"][tr] if by_patient else None
	out = {}
	with contextlib.redirect_stdout(io.StringIO()):
		out["classical_xgb"] = train_classical_xgb(fd, groups=g)["auc_roc"]
		out["classical_svm"] = train_classical_svm(fd, score="decision", groups=g)["auc_roc"]
		out["classical_logreg"] = train_classical_logreg(fd, groups=g)["auc_roc"]
		fit, stop = inner_split_any(y_tr, d["patient"][tr], seed, by_patient)
		nd = {"X_train": fd["X_train"][fit], "y_train": y_tr[fit],
			  "X_val": fd["X_val"], "y_val": fd["y_val"]}
		out["classical_mlp"] = train_classical_mlp(
			nd, init_seed=seed, stop_data=(fd["X_train"][stop], y_tr[stop]),
			restore_best=True)["auc_roc"]
	return out


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--out", default="results")
	args = ap.parse_args()
	out_dir = Path(args.out)
	if not out_dir.is_absolute():
		out_dir = _THIS / out_dir

	full = D.load(cache_path=out_dir / "cache" / "data_v11.npz")
	# The dissertation's labels: v06's rules leave the 14 extra controls unlabelled.
	meta = assign_labels(pd.read_csv(DATA_DIR / "GSE76809_metadata.csv")).set_index("sample_id")
	old_ok = np.array([meta.loc[s, "label"] >= 0 for s in full["sample_id"]])
	assert old_ok.sum() == 266 and (full["y"][old_ok] == 0).sum() == 38

	results = {}
	for labels in ("thesis_266", "v11_280"):
		keep = old_ok if labels == "thesis_266" else np.ones(len(old_ok), bool)
		d = {k: (v[keep] if isinstance(v, np.ndarray) and v.ndim >= 1 and len(v) == len(keep) else v)
			 for k, v in full.items()}
		for split in ("per_sample", "per_patient"):
			by_patient = split == "per_patient"
			cell = {m: [] for m in MODELS}
			overlap = []
			for r in range(N_REPEATS):
				seed0 = D.SEED + 1 + r
				if by_patient:
					splitter = StratifiedGroupKFold(5, shuffle=True, random_state=seed0)
					folds = splitter.split(d["X"], d["strat"], groups=d["patient"])
				else:
					splitter = StratifiedKFold(5, shuffle=True, random_state=seed0)
					folds = splitter.split(d["X"], d["strat"])
				for k, (tr, va) in enumerate(folds):
					seen = set(d["patient"][tr])
					overlap.append(np.mean([p in seen for p in d["patient"][va]]))
					res = run_fold(d, tr, va, D.cv_seed(r, k), by_patient)
					for m in MODELS:
						cell[m].append(res[m])
			results[f"{labels}|{split}"] = {
				"n_samples": int(len(d["y"])), "n_controls": int((d["y"] == 0).sum()),
				"eval_samples_sharing_a_patient": float(np.mean(overlap)),
				"models": {m: {"mean_auc": float(np.mean(v)), "sd_auc": float(np.std(v, ddof=1)),
							   "aucs": v} for m, v in cell.items()}}
			print(labels, split, {m: round(results[f'{labels}|{split}']['models'][m]['mean_auc'], 3)
								  for m in MODELS}, flush=True)
	(out_dir / "decomposition.json").write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
	main()
