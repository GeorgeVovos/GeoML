"""Merge the v11 task results, run the statistics and write the summary.

  python merge.py --out results

Writes results/v11_results.json (every number) and results/SUMMARY.md
(tables). Runs on whatever task files exist, so it can be used on a partial
run; the summary says what is missing.

Statistics
- Cross-validation: 5 repeats x 5 folds = 25 paired AUC differences per
  comparison. Corrected repeated k-fold CV t-test (Nadeau and Bengio 2003;
  Bouckaert and Frank 2004): t = mean / sqrt((1/n + n_test/n_train) var),
  df = n - 1, with the mean fold sizes of this run. Holm over the
  dissertation's family of six, and over the family of eight with the
  logistic regression. 95% confidence interval from the same standard error.
  Minimum detectable effect at 50% and 80% power as in the dissertation.
- Per-tissue AUC: out-of-fold scores of a repeat pooled over its 5 folds.
- Held-out set: the VQC and the MLP from 5 seeds (mean and SD); stratified
  bootstrap 95% interval of each AUC (seed 0 for the two neural models);
  McNemar on the seed-0 predictions.
- Sample efficiency (v08 design): the VQC's three initialisations are
  averaged per subsample first, so the 20 subsamples are the unit.
- Ablation: contrasts against the reference encoding with Holm over the
  four fixed encodings; the 2x2 design (projection learned/frozen x loaded
  once/at every layer) as two main effects and their interaction.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import optimize, stats
from sklearn.metrics import roc_auc_score

_THIS = Path(__file__).resolve().parent
_ROOT = _THIS.parent
sys.path.insert(0, str(_ROOT))
from shared.stats_utils import holm_bonferroni, mcnemars_test  # noqa: E402

MODELS = ["quantum_vqc", "quantum_kernel", "classical_mlp", "classical_svm",
		  "classical_xgb", "classical_logreg"]
NAMES = {"quantum_vqc": "VQC", "quantum_kernel": "Quantum kernel", "classical_mlp": "MLP",
		 "classical_svm": "RBF SVM", "classical_xgb": "XGBoost",
		 "classical_logreg": "L1 logistic regression", "tissue_only": "Tissue only (baseline)"}
FAMILY6 = [("quantum_kernel", "classical_xgb"), ("quantum_kernel", "classical_svm"),
		   ("quantum_vqc", "quantum_kernel"), ("quantum_vqc", "classical_xgb"),
		   ("quantum_vqc", "classical_mlp"), ("quantum_vqc", "classical_svm")]
EXTRA8 = [("quantum_vqc", "classical_logreg"), ("quantum_kernel", "classical_logreg")]
FIXED_ENCODINGS = ["angle", "dense_angle", "amplitude", "iqp"]
TWO_BY_TWO = ["data_reuploading", "reuploading_frozen", "projection_once", "projection_once_frozen"]
FRACTIONS = [0.10, 0.20, 0.30, 0.50, 0.75, 1.0]
DEC_MODELS = ["classical_xgb", "classical_svm", "classical_logreg", "classical_mlp"]


def load_parts(out: Path):
	parts = {}
	for f in sorted((out / "parts").glob("*.json")):
		rec = json.loads(f.read_text())
		parts[rec["task"]] = rec
	return parts


def corrected_test(diffs, n_train, n_test):
	d = np.asarray(diffs, float)
	n = len(d)
	mean, sd = float(d.mean()), float(d.std(ddof=1))
	corr = 1.0 / n + n_test / n_train
	se = np.sqrt(corr) * sd
	t = mean / se if se > 0 else 0.0
	df = n - 1
	p = float(2 * stats.t.sf(abs(t), df)) if se > 0 else 1.0
	tcrit = float(stats.t.ppf(0.975, df))

	def power(ncp):
		return 1 - stats.nct.cdf(tcrit, df, ncp) + stats.nct.cdf(-tcrit, df, ncp)

	# Bracket the root by doubling: the noncentral t returns NaN for very
	# large noncentrality with few degrees of freedom.
	hi = 1.0
	while power(hi) < 0.8:
		hi *= 2.0
	ncp80 = optimize.brentq(lambda x: power(x) - 0.8, 0.0, hi)
	return {"n": n, "mean_diff": mean, "sd_diff": sd, "t": float(t), "df": df, "p": p,
			"ci95": [mean - tcrit * se, mean + tcrit * se],
			"std_effect": mean / sd if sd > 0 else 0.0,
			"mde50": tcrit * se, "mde80": ncp80 * se,
			"correction": corr}


def auc_or_nan(y, s):
	y = np.asarray(y)
	return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else float("nan")


def bootstrap_auc(y, s, n_boot=2000, seed=2026):
	y, s = np.asarray(y), np.asarray(s, float)
	rng = np.random.RandomState(seed)
	pos, neg = np.where(y == 1)[0], np.where(y == 0)[0]
	vals = []
	for _ in range(n_boot):
		idx = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
		vals.append(roc_auc_score(y[idx], s[idx]))
	return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def fmt(x, nd=3):
	return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


# --------------------------------------------------------------------------- #

def cross_validation(parts, ann):
	y_all = np.asarray(ann["y"])
	tissue = np.asarray(ann["tissue"])
	per = defaultdict(dict)            # model -> (r, k) -> result
	for task, rec in parts.items():
		if not task.startswith("cv:"):
			continue
		_, r, k, _ = task.split(":")
		for m, res in rec["result"].items():
			per[m][(int(r[1:]), int(k[1:]))] = res
	complete = sorted(set.intersection(*[set(per[m]) for m in MODELS])) if all(per[m] for m in MODELS) else []
	out = {"splits_complete": len(complete), "models": {}, "comparisons": {}, "per_tissue": {}}
	if not complete:
		return out

	n_val = np.mean([len(per["quantum_vqc"][s]["idx"]) for s in complete])
	n_train = len(POOL) - n_val
	out["n_train_mean"], out["n_test_mean"] = float(n_train), float(n_val)

	A = {m: np.array([per[m][s]["auc"] for s in complete]) for m in MODELS}
	repeats = sorted({r for r, _ in complete})
	for m in MODELS:
		rep_means = [float(np.mean([per[m][s]["auc"] for s in complete if s[0] == r])) for r in repeats]
		out["models"][m] = {
			"mean_auc": float(A[m].mean()), "sd_auc": float(A[m].std(ddof=1)),
			"repeat_means": rep_means,
			"mean_accuracy": float(np.mean([per[m][s]["accuracy"] for s in complete])),
			"mean_f1": float(np.mean([per[m][s]["f1"] for s in complete])),
			"aucs": {f"r{r}k{k}": per[m][(r, k)]["auc"] for r, k in complete},
		}
		if m in ("quantum_vqc", "classical_mlp"):
			out["models"][m]["mean_best_epoch"] = float(np.mean([per[m][s].get("best_epoch", np.nan) for s in complete]))
			out["models"][m]["mean_last_epoch"] = float(np.mean([per[m][s].get("last_epoch", np.nan) for s in complete]))
		if m in ("quantum_kernel", "classical_svm", "classical_xgb", "classical_logreg"):
			bp = defaultdict(int)
			for s in complete:
				bp[json.dumps(per[m][s].get("best_params"), sort_keys=True)] += 1
			out["models"][m]["best_params_counts"] = dict(bp)

	if len(complete) < 3:
		return out
	rows6 =[corrected_test(A[a] - A[b], n_train, n_val) for a, b in FAMILY6]
	rows8 = rows6 + [corrected_test(A[a] - A[b], n_train, n_val) for a, b in EXTRA8]
	h6 = holm_bonferroni([r["p"] for r in rows6])
	h8 = holm_bonferroni([r["p"] for r in rows8])
	for i, ((a, b), row) in enumerate(zip(FAMILY6 + EXTRA8, rows8)):
		row["holm6"] = h6[i] if i < 6 else None
		row["holm8"] = h8[i]
		# The single 5-fold CV of each repeat, as the dissertation ran it once.
		row["per_repeat_mean_diff"] = [float(np.mean([per[a][s]["auc"] - per[b][s]["auc"]
													  for s in complete if s[0] == r])) for r in repeats]
		out["comparisons"][f"{a} - {b}"] = row

	# Per tissue: pooled out-of-fold scores of each repeat; plus a baseline
	# that scores each sample by the case fraction of its tissue in the
	# training part of its fold (what a model learns from tissue alone).
	for m in MODELS + ["tissue_only"]:
		res_t = defaultdict(list)
		for r in repeats:
			idx, sc = [], []
			for k in range(5):
				if (r, k) not in complete:
					continue
				src = per["quantum_vqc"][(r, k)] if m == "tissue_only" else per[m][(r, k)]
				ii = np.asarray(src["idx"])
				if m == "tissue_only":
					val = set(ii.tolist())
					train = np.array([i for i in POOL if i not in val])
					frac = {t: y_all[train][tissue[train] == t].mean() for t in np.unique(tissue)}
					s = np.array([frac[tissue[i]] for i in ii])
				else:
					s = np.asarray(src["scores"])
				idx.append(ii); sc.append(s)
			idx, sc = np.concatenate(idx), np.concatenate(sc)
			res_t["all"].append(auc_or_nan(y_all[idx], sc))
			for t in np.unique(tissue):
				mask = tissue[idx] == t
				res_t[t].append(auc_or_nan(y_all[idx][mask], sc[mask]))
		out["per_tissue"][m] = {t: float(np.nanmean(v)) for t, v in res_t.items()}
	return out


def holdout(parts, ann):
	y_all = np.asarray(ann["y"])
	out = {"models": {}, "mcnemar": {}}
	neural = defaultdict(dict)
	for task, rec in parts.items():
		if task.startswith("holdout:neural:s"):
			s = int(task.split(":")[2][1:])
			for m, res in rec["result"].items():
				neural[m][s] = res
	single = {}
	for t in ("holdout:classical", "holdout:qk"):
		if t in parts:
			single.update(parts[t]["result"])
	for m, res in single.items():
		y = y_all[res["idx"]]
		out["models"][m] = {"auc": res["auc"], "accuracy": res["accuracy"], "f1": res["f1"],
							"auc_ci95": bootstrap_auc(y, res["scores"]), "time_s": res["time_s"],
							"best_params": res.get("best_params")}
	for m, seeds in neural.items():
		s0 = seeds.get(0)
		aucs = [seeds[s]["auc"] for s in sorted(seeds)]
		out["models"][m] = {
			"auc": float(np.mean(aucs)), "auc_sd_over_seeds": float(np.std(aucs, ddof=1)) if len(aucs) > 1 else None,
			"auc_by_seed": aucs, "n_seeds": len(aucs),
			"accuracy": float(np.mean([seeds[s]["accuracy"] for s in seeds])),
			"f1": float(np.mean([seeds[s]["f1"] for s in seeds])),
			"auc_ci95_seed0": bootstrap_auc(y_all[s0["idx"]], s0["scores"]) if s0 else None,
			"time_s": float(np.mean([seeds[s]["time_s"] for s in seeds])),
			"best_epochs": [seeds[s].get("best_epoch") for s in sorted(seeds)],
			"last_epochs": [seeds[s].get("last_epoch") for s in sorted(seeds)],
		}
	preds = {m: single[m] for m in single}
	for m in neural:
		if 0 in neural[m]:
			preds[m] = neural[m][0]
	for a, b in [("quantum_vqc", "classical_mlp"), ("quantum_vqc", "classical_xgb"),
				 ("quantum_kernel", "classical_svm")]:
		if a in preds and b in preds and preds[a]["idx"] == preds[b]["idx"]:
			y = y_all[preds[a]["idx"]]
			out["mcnemar"][f"{a} - {b}"] = mcnemars_test(y, np.asarray(preds[a]["pred_binary"]),
														  np.asarray(preds[b]["pred_binary"]))
	test_idx = next((v["idx"] for v in list(single.values()) + [s[0] for s in neural.values() if 0 in s]), None)
	if test_idx is not None:
		out["n_test"] = len(test_idx)
		out["test_controls"] = int((y_all[test_idx] == 0).sum())
	t = {m: v["time_s"] for m, v in out["models"].items()}
	if "quantum_vqc" in t:
		out["time_ratios"] = {f"quantum_vqc / {m}": t["quantum_vqc"] / t[m] for m in t if m != "quantum_vqc"}
	if "quantum_kernel" in t:
		out.setdefault("time_ratios", {}).update(
			{f"quantum_kernel / {m}": t["quantum_kernel"] / t[m] for m in t if m.startswith("classical")})
	return out


def curves(parts):
	acc = defaultdict(lambda: defaultdict(list))
	sizes = {}
	for task, rec in parts.items():
		if not task.startswith("curve:"):
			continue
		fi = int(task.split(":")[1][1:])
		for m, res in rec["result"].items():
			acc[m][FRACTIONS[fi]].append(res["auc"])
			sizes[FRACTIONS[fi]] = (res["n_train"], res["train_controls"])
	return {"sizes": {str(f): {"n_train": v[0], "controls": v[1]} for f, v in sorted(sizes.items())},
			"models": {m: {str(f): {"mean": float(np.mean(v)), "aucs": v, "n": len(v)}
						   for f, v in sorted(fr.items())} for m, fr in acc.items()}}


def efficiency(parts):
	acc = defaultdict(lambda: defaultdict(dict))     # m -> n -> s -> auc
	for task, rec in parts.items():
		if not task.startswith("eff:"):
			continue
		_, n, s = task.split(":")
		n, s = int(n[1:]), int(s[1:])
		for m, res in rec["result"].items():
			acc[m][n][s] = float(np.mean([r["auc"] for r in res])) if isinstance(res, list) else res["auc"]
	out = {"models": {}, "vqc_minus_mlp": {}}
	rng = np.random.RandomState(2026)
	for m, by_n in acc.items():
		out["models"][m] = {}
		for n, by_s in sorted(by_n.items()):
			v = np.array([by_s[s] for s in sorted(by_s)])
			boots = [rng.choice(v, len(v)).mean() for _ in range(2000)]
			out["models"][m][str(n)] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else None,
										"ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
										"n_subsamples": len(v)}
	if "quantum_vqc" in acc and "classical_mlp" in acc:
		for n in acc["quantum_vqc"]:
			common = sorted(set(acc["quantum_vqc"][n]) & set(acc["classical_mlp"][n]))
			d = np.array([acc["quantum_vqc"][n][s] - acc["classical_mlp"][n][s] for s in common])
			if len(d) > 1:
				w = stats.wilcoxon(d) if np.any(d != 0) else None
				out["vqc_minus_mlp"][str(n)] = {"mean": float(d.mean()), "mlp_ahead": int((d < 0).sum()),
												"n": len(d), "wilcoxon_p": float(w.pvalue) if w else 1.0}
	return out


def ablation(parts, cv_per_vqc, n_sizes=None):
	per = defaultdict(dict)    # enc -> (r, k) -> auc
	for task, rec in parts.items():
		if task.startswith("abl:"):
			_, enc, r, k = task.split(":")
			per[enc][(int(r[1:]), int(k[1:]))] = rec["result"][enc]["auc"]
	out = {"consistency_check": None}
	if (0, 0) in per.get("data_reuploading", {}) and (0, 0) in cv_per_vqc:
		out["consistency_check"] = {"ablation_reference_r0k0": per["data_reuploading"][(0, 0)],
									"cv_vqc_r0k0": cv_per_vqc[(0, 0)],
									"identical": per["data_reuploading"][(0, 0)] == cv_per_vqc[(0, 0)]}
	per["data_reuploading"] = dict(cv_per_vqc)      # the reference arm is the CV VQC
	arms = ["data_reuploading"] + FIXED_ENCODINGS + TWO_BY_TWO[1:]
	splits = sorted(set.intersection(*[set(per[a]) for a in arms])) if all(per.get(a) for a in arms) else []
	out["splits_complete"] = len(splits)
	if len(splits) < 3:
		return out
	n_val = 45.0 if not n_sizes else n_sizes[1]
	n_train = len(POOL) - n_val if not n_sizes else n_sizes[0]
	A = {a: np.array([per[a][s] for s in splits]) for a in arms}
	out["arms"] = {a: {"mean_auc": float(A[a].mean()), "sd_auc": float(A[a].std(ddof=1))} for a in arms}
	rows = [corrected_test(A[e] - A["data_reuploading"], n_train, n_val) for e in FIXED_ENCODINGS]
	for e, row, h in zip(FIXED_ENCODINGS, rows, holm_bonferroni([r["p"] for r in rows])):
		row["holm4"] = h
		out.setdefault("vs_reference", {})[e] = row
	means = [A[a].mean() for a in ["data_reuploading"] + FIXED_ENCODINGS]
	out["range_original_five"] = float(max(means) - min(means))
	out["range_in_reference_sd"] = out["range_original_five"] / float(A["data_reuploading"].std(ddof=1))
	ru, rf, ou, of = (A["data_reuploading"], A["reuploading_frozen"],
					  A["projection_once"], A["projection_once_frozen"])
	f_rows = {"learned_vs_frozen": corrected_test(((ru - rf) + (ou - of)) / 2, n_train, n_val),
			  "every_layer_vs_once": corrected_test(((ru - ou) + (rf - of)) / 2, n_train, n_val),
			  "interaction": corrected_test((ru - rf) - (ou - of), n_train, n_val)}
	for (k, row), h in zip(f_rows.items(), holm_bonferroni([r["p"] for r in f_rows.values()])):
		row["holm3"] = h
	out["two_by_two"] = f_rows
	return out


# --------------------------------------------------------------------------- #

def summary_md(R, desc, missing):
	L = ["# v11 — corrected protocol: results", ""]
	if missing:
		L += [f"**Partial run:** {len(missing)} of the planned tasks have no result yet.", ""]
	L += ["## Data", "",
		  f"{desc['samples']} samples from {desc['patients']} patients; "
		  f"{desc['control_patients']} control patients.", "",
		  "| Tissue | Cases (patients) | Controls (patients) |", "|---|---|---|"]
	for t, v in desc["by_tissue"].items():
		L.append(f"| {t} | {v['cases']} ({v['case_patients']}) | {v['controls']} ({v['control_patients']}) |")
	cv = R["cross_validation"]
	if cv.get("splits_complete"):
		L += ["", f"## Cross-validation ({cv['splits_complete']} of 25 patient-grouped splits)", "",
			  "| Model | Mean AUC | SD | Range of the 5 repeat means | Accuracy | F1 |", "|---|---|---|---|---|---|"]
		for m in sorted(MODELS, key=lambda m: -cv["models"][m]["mean_auc"]):
			v = cv["models"][m]
			L.append(f"| {NAMES[m]} | {fmt(v['mean_auc'])} | {fmt(v['sd_auc'])} | "
					 f"{fmt(min(v['repeat_means']))}–{fmt(max(v['repeat_means']))} | "
					 f"{fmt(v['mean_accuracy'])} | {fmt(v['mean_f1'])} |")
	if cv.get("comparisons"):
		L += ["", "### Comparisons (corrected repeated-CV t-test)", "",
			  "| Pair | Mean diff | 95% CI | p | Holm (6) | Holm (8) | Std. effect | MDE 80% |",
			  "|---|---|---|---|---|---|---|---|"]
		for k, row in cv["comparisons"].items():
			a, b = k.split(" - ")
			L.append(f"| {NAMES[a]} − {NAMES[b]} | {row['mean_diff']:+.3f} | "
					 f"{row['ci95'][0]:+.3f} to {row['ci95'][1]:+.3f} | {row['p']:.4f} | "
					 f"{fmt(row['holm6'], 4)} | {row['holm8']:.4f} | {row['std_effect']:+.2f} | {row['mde80']:.3f} |")
	if cv.get("per_tissue"):
		L += ["", "### AUC within each tissue (pooled out-of-fold scores, mean over repeats)", "",
			  "| Model | All | Blood | Oesophagus | Skin |", "|---|---|---|---|---|"]
		for m in MODELS + ["tissue_only"]:
			v = cv["per_tissue"][m]
			L.append(f"| {NAMES[m]} | {fmt(v.get('all'))} | {fmt(v.get('blood'))} | "
					 f"{fmt(v.get('oesophagus'))} | {fmt(v.get('skin'))} |")
	ho = R["holdout"]
	if ho["models"]:
		L += ["", f"## Held-out set ({ho.get('n_test', '?')} samples, {ho.get('test_controls', '?')} controls)", "",
			  "| Model | AUC | 95% CI | Accuracy | F1 | Time (s) |", "|---|---|---|---|---|---|"]
		for m in sorted(ho["models"], key=lambda m: -ho["models"][m]["auc"]):
			v = ho["models"][m]
			ci = v.get("auc_ci95") or v.get("auc_ci95_seed0")
			extra = (f" (SD {fmt(v['auc_sd_over_seeds'])} over {v['n_seeds']} seeds)"
					 if v.get("n_seeds", 1) > 1 else "")
			L.append(f"| {NAMES[m]} | {fmt(v['auc'])}{extra} | {fmt(ci[0])}–{fmt(ci[1])} | "
					 f"{fmt(v['accuracy'])} | {fmt(v['f1'])} | {v['time_s']:.1f} |")
		if ho.get("mcnemar"):
			L += ["", "McNemar (seed-0 predictions): " + "; ".join(
				f"{NAMES[k.split(' - ')[0]]} vs {NAMES[k.split(' - ')[1]]} p = {p:.3f}" for k, p in ho["mcnemar"].items())]
	lc = R["curves"]
	if lc["models"]:
		fr = sorted(lc["sizes"], key=float)
		L += ["", "## Learning curve (held-out AUC, mean of 3 subsets)", "",
			  "| Model | " + " | ".join(f"{float(f)*100:.0f}% (n={lc['sizes'][f]['n_train']})" for f in fr) + " |",
			  "|---|" + "---|" * len(fr)]
		for m in MODELS:
			if m in lc["models"]:
				L.append(f"| {NAMES[m]} | " + " | ".join(fmt(lc["models"][m].get(f, {}).get("mean")) for f in fr) + " |")
	ef = R["efficiency"]
	if ef["models"]:
		ns = sorted({n for v in ef["models"].values() for n in v}, key=int)
		L += ["", "## Sample efficiency (v08 design; held-out AUC, mean over 20 subsamples, 95% CI)", "",
			  "| Model | " + " | ".join(f"{n} per class" for n in ns) + " |", "|---|" + "---|" * len(ns)]
		for m in MODELS:
			if m in ef["models"]:
				cells = []
				for n in ns:
					v = ef["models"][m].get(n)
					cells.append(f"{fmt(v['mean'])} ({fmt(v['ci95'][0])}–{fmt(v['ci95'][1])})" if v else "–")
				L.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
		for n, v in ef["vqc_minus_mlp"].items():
			L.append(f"\nVQC − MLP at {n} per class: {v['mean']:+.3f}; the MLP is ahead on "
					 f"{v['mlp_ahead']} of {v['n']} subsamples (Wilcoxon p = {v['wilcoxon_p']:.3f}).")
	ab = R["ablation"]
	if ab.get("arms"):
		L += ["", f"## Encoding ablation ({ab['splits_complete']} splits)", "",
			  "| Encoding | Mean AUC | SD | Diff. vs reference | 95% CI | Holm (4) |", "|---|---|---|---|---|---|"]
		for a, v in sorted(ab["arms"].items(), key=lambda kv: -kv[1]["mean_auc"]):
			r = ab.get("vs_reference", {}).get(a)
			L.append(f"| {a} | {fmt(v['mean_auc'])} | {fmt(v['sd_auc'])} | "
					 + (f"{r['mean_diff']:+.3f} | {r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f} | {r['holm4']:.4f} |"
						if r else "– | – | – |"))
		L += ["", f"Range of the original five: {ab['range_original_five']:.3f} "
			  f"({ab['range_in_reference_sd']:.2f} reference SDs).", "",
			  "| 2x2 effect | Mean | 95% CI | p | Holm (3) |", "|---|---|---|---|---|"]
		for k, r in ab["two_by_two"].items():
			L.append(f"| {k} | {r['mean_diff']:+.3f} | {r['ci95'][0]:+.3f} to {r['ci95'][1]:+.3f} | "
					 f"{r['p']:.4f} | {r['holm3']:.4f} |")
	dec = R.get("decomposition")
	if dec:
		L += ["", "## Where the drop comes from (decompose_fast.py: fast models, 5x5 CV on all samples)", "",
			  "| Labels | Splits | Eval. samples sharing a patient | " + " | ".join(NAMES[m] for m in DEC_MODELS) + " |",
			  "|---|---|---|" + "---|" * len(DEC_MODELS)]
		for key, v in dec.items():
			lab, spl = key.split("|")
			L.append(f"| {lab} ({v['n_controls']} controls) | {spl.replace('_', ' ')} | "
					 f"{100 * v['eval_samples_sharing_a_patient']:.0f}% | "
					 + " | ".join(fmt(v["models"][m]["mean_auc"]) for m in DEC_MODELS) + " |")
		L += ["", "The main cross-validation above uses only the 224-sample training pool; "
			  "the same models on all 280 samples (last row) score 0.05 to 0.09 higher. "
			  "With 34 control patients, which patients are held out moves the level that much."]
	if ab.get("consistency_check"):
		c = ab["consistency_check"]
		L += ["", f"Consistency check (v09 model, reference encoding = v06 VQC on split r0k0): "
			  f"{'identical' if c['identical'] else 'DIFFERENT'} ({c['ablation_reference_r0k0']:.4f} / {c['cv_vqc_r0k0']:.4f})."]
	return "\n".join(L) + "\n"


POOL = []


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--out", default="results")
	args = ap.parse_args()
	out = Path(args.out)
	if not out.is_absolute():
		out = _THIS / out
	splits = json.loads((out / "splits.json").read_text())
	ann = splits["samples"]
	POOL.extend(splits["splits"]["pool"])
	parts = load_parts(out)

	sys.path.insert(0, str(_THIS))
	from launch import all_tasks
	planned = [t for tier in all_tasks() for t in tier]
	missing = [t for t in planned if t not in parts]

	cv = cross_validation(parts, ann)
	cv_vqc = {}
	for task, rec in parts.items():
		if task.startswith("cv:") and task.endswith(":vqc"):
			_, r, k, _ = task.split(":")
			cv_vqc[(int(r[1:]), int(k[1:]))] = rec["result"]["quantum_vqc"]["auc"]
	R = {"description": splits["description"], "cross_validation": cv,
		 "holdout": holdout(parts, ann), "curves": curves(parts),
		 "efficiency": efficiency(parts),
		 "ablation": ablation(parts, cv_vqc, (cv["n_train_mean"], cv["n_test_mean"])
							  if "n_train_mean" in cv else None),
		 "decomposition": (json.loads((out / "decomposition.json").read_text())
						   if (out / "decomposition.json").exists() else None),
		 "tasks_done": len(parts), "tasks_missing": missing,
		 "versions": next(iter(parts.values()))["versions"] if parts else None}
	(out / "v11_results.json").write_text(json.dumps(R, indent=1, default=float))
	md = summary_md(R, splits["description"], missing)
	(out / "SUMMARY.md").write_text(md, encoding="utf-8")
	print(md)


if __name__ == "__main__":
	main()
