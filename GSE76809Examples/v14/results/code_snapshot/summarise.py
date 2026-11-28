"""Statistics of v14 and its summary.

  python summarise.py --out results

Reads results/parts (v14) and the results of v11, v12 and v13, which v14 does
not change. Writes results/v14_results.json and results/SUMMARY.md. It can be
run while tasks are still missing; a section is written when its tasks are
complete.

1. Stages 3 to 6. The main experiment with stages 3 to 6 fitted on the
   training part of every split (outer) and with every stage fitted inside the
   inner splits as well (full), next to the reported run (v11) and to the run
   of v13, which nests stages 8 to 11 alone. Statistics as in v11's merge.py.
2. Held-out set. A bootstrap over patients of the difference between two
   arms, from the stored scores of the reported run.
3. The other experiments with every stage inside the inner splits: encoding
   ablation, control models, the run without the follow-up biopsies, learning
   curve and sample efficiency, next to the stored results of v11 and v12.
4. The kernel arm from state vectors with every state prepared once.
5. The two quantum models with gate noise, readout errors and shots.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

_THIS = Path(__file__).resolve().parent
_ROOT = _THIS.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "v11"))
sys.path.insert(0, str(_ROOT / "v12"))
import merge as M11  # noqa: E402  (corrected test, the statistics of v11, model names, the family of six)
import followup  # noqa: E402
from shared.stats_utils import holm_bonferroni  # noqa: E402

CV = [(r, k) for r in range(5) for k in range(5)]
MODELS = M11.MODELS
TUNED = ["classical_xgb", "classical_svm", "classical_logreg", "quantum_kernel"]
NEURAL = ["quantum_vqc", "classical_mlp"]
PART = {"quantum_vqc": "vqc", "quantum_kernel": "qk", "classical_mlp": "other",
		"classical_svm": "other", "classical_xgb": "other", "classical_logreg": "other"}
HOLDOUT_PART = {"quantum_kernel": "qk", "classical_svm": "classical", "classical_xgb": "classical",
				"classical_logreg": "classical"}
LONG = {"quantum_vqc": "Variational quantum classifier", "quantum_kernel": "Quantum kernel",
		"classical_mlp": "Neural network (twin of the classifier)", "classical_svm": "RBF support-vector machine",
		"classical_xgb": "XGBoost", "classical_logreg": "Logistic regression"}
CONTROLS = ["no_entangler", "random_projection"]
LEVELS = ["0.0", "0.001", "0.003", "0.01", "0.03"]
SHOTS = ["None", "10000", "1000", "100"]
MAIN = [f"holdout:neural:s{s}" for s in range(5)] + ["holdout:classical", "holdout:qk"] + \
	   [f"r{r}:k{k}:{w}" for r, k in CV for w in ("vqc", "other", "qk")]


def load(folder: Path):
	return {rec["task"]: rec for rec in (json.loads(f.read_text()) for f in sorted((folder / "parts").glob("*.json")))}


def shaped(recs, prefix):
	"""The tasks ``prefix``:... under the names that v11 gives them."""
	out = {}
	for t in MAIN:
		if f"{prefix}:{t}" in recs:
			out[t if t.startswith("holdout") else "cv:" + t] = recs[f"{prefix}:{t}"]
	return out


def test_row(diff, n_train, n_val):
	t = M11.corrected_test(diff, n_train, n_val)
	return {"mean": t["mean_diff"], "ci95": t["ci95"], "p": t["p"], "sd": t["sd_diff"],
			"min": float(np.min(diff)), "max": float(np.max(diff)),
			"higher": int((np.asarray(diff) > 0).sum()), "lower": int((np.asarray(diff) < 0).sum())}


def uncorrected(row):
	return float(2 * stats.t.sf(abs(row["mean_diff"]) * np.sqrt(row["n"]) / row["sd_diff"], row["df"])) if row["sd_diff"] > 0 else 1.0


def cv_aucs(parts):
	return {m: np.array([parts[f"cv:r{r}:k{k}:{PART[m]}"]["result"][m]["auc"] for r, k in CV]) for m in MODELS}


# --------------------------------------------------------------------------- #
# 1. The main experiment under four protocols
# --------------------------------------------------------------------------- #

def protocols(P, ann):
	out = {"tasks": {k: len(v) for k, v in P.items()}, "runs": {}, "changes": {}}
	A = {}
	for name, parts in P.items():
		if len(parts) < len(MAIN):
			continue
		cv, ho = M11.cross_validation(parts, ann), M11.holdout(parts, ann)
		for row in cv["comparisons"].values():
			row["p_uncorrected"] = uncorrected(row)
		A[name] = cv_aucs(parts)
		out["runs"][name] = {
			"cv": {m: {k: cv["models"][m][k] for k in ("mean_auc", "sd_auc", "aucs")} for m in MODELS},
			"comparisons": {k: v for k, v in cv["comparisons"].items() if v["holm6"] is not None},
			"per_tissue": cv["per_tissue"],
			"holdout": {m: {k: v for k, v in ho["models"][m].items() if k in ("auc", "auc_by_seed", "best_params")} for m in MODELS},
			"uncorrected_below_0.05": int(sum(v["p_uncorrected"] < 0.05 for v in cv["comparisons"].values() if v["holm6"] is not None)),
			"smallest_corrected_p": float(min(v["p"] for v in cv["comparisons"].values() if v["holm6"] is not None))}
		out["n_train_mean"], out["n_test_mean"] = cv["n_train_mean"], cv["n_test_mean"]
		for (r, k) in CV:
			for m in MODELS:
				assert parts[f"cv:r{r}:k{k}:{PART[m]}"]["result"][m]["idx"] == \
					P["reported"][f"cv:r{r}:k{k}:{PART[m]}"]["result"][m]["idx"], "splits differ from the reported run"
	n_tr, n_va = out.get("n_train_mean"), out.get("n_test_mean")
	for new, base in (("outer", "reported"), ("full", "nested"), ("nested", "reported"), ("full", "reported")):
		if new in A and base in A:
			out["changes"][f"{new} - {base}"] = {
				"models": {m: test_row(A[new][m] - A[base][m], n_tr, n_va) for m in MODELS},
				"comparisons": {f"{a} - {b}": test_row((A[new][a] - A[new][b]) - (A[base][a] - A[base][b]), n_tr, n_va)
								for a, b in M11.FAMILY6}}
	return out, A


def stage_statistics(recs, P):
	"""What the stages give on the 25 training parts and on the training pool."""
	out = {}
	rows = [recs[f"outer:r{r}:k{k}:other"]["stages"] for r, k in CV if f"outer:r{r}:k{k}:other" in recs]
	if len(rows) == len(CV):
		for key in rows[0]:
			v = np.array([x[key] for x in rows], float)
			out[key] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max()), "sum": float(v.sum())}
	if "outer:holdout:classical" in recs:
		out["final_training_run"] = recs["outer:holdout:classical"]["stages"]
	if len(P.get("full", {})) == len(MAIN):
		tune = {}
		for m in TUNED:
			res = [P["full"][f"cv:r{r}:k{k}:{PART[m]}"]["result"][m] for r, k in CV]
			rep = [P["reported"][f"cv:r{r}:k{k}:{PART[m]}"]["result"][m] for r, k in CV]
			tune[m] = {"inner_auc": float(np.mean([x["inner_auc"] for x in res])),
					   "outer_auc": float(np.mean([x["auc"] for x in res])),
					   "splits_with_the_setting_of_the_reported_run": int(sum(a["best_params"] == b["best_params"] for a, b in zip(res, rep)))}
		for m in NEURAL:
			res = [P["full"][f"cv:r{r}:k{k}:{PART[m]}"]["result"][m] for r, k in CV]
			tune[m] = {"stopping_auc": float(np.mean([x["best_val_auc"] for x in res])),
					   "outer_auc": float(np.mean([x["auc"] for x in res])),
					   "best_epoch": float(np.mean([x["best_epoch"] for x in res]))}
		out["inner_estimates_full"] = tune
	return out


# --------------------------------------------------------------------------- #
# 2. Paired comparison on the held-out set
# --------------------------------------------------------------------------- #

def paired_holdout(p11, ann, v13, n_boot=2000, seed=2026):
	"""Patients are resampled within their class, each with all of his or her
	samples, as in v13. In every resample the AUC of each arm is computed on
	the same samples; for the two neural models it is the mean over the five
	seeds, the value that the thesis reports."""
	y_all, patient = np.asarray(ann["y"]), np.asarray(ann["patient"])
	scores = {}
	for m in MODELS:
		recs = ([p11[f"holdout:neural:s{s}"]["result"][m] for s in range(5)] if m in NEURAL
				else [p11[f"holdout:{HOLDOUT_PART[m]}"]["result"][m]])
		idx = np.asarray(recs[0]["idx"])
		assert all(r["idx"] == recs[0]["idx"] for r in recs)
		scores[m] = [np.asarray(r["scores"], float) for r in recs]
	y, pat = y_all[idx], patient[idx]
	members = {p: np.where(pat == p)[0] for p in np.unique(pat)}
	pos = sorted(p for p, i in members.items() if y[i[0]] == 1)
	neg = sorted(p for p, i in members.items() if y[i[0]] == 0)
	rng = np.random.RandomState(seed)
	B = {m: np.empty(n_boot) for m in MODELS}
	B0 = {m: np.empty(n_boot) for m in MODELS}                 # first seed alone, as v13 resampled it
	for b in range(n_boot):
		drawn = list(rng.choice(pos, len(pos))) + list(rng.choice(neg, len(neg)))
		ii = np.concatenate([members[p] for p in drawn])
		for m in MODELS:
			a = [roc_auc_score(y[ii], s[ii]) for s in scores[m]]
			B[m][b], B0[m][b] = np.mean(a), a[0]
	obs = {m: float(np.mean([roc_auc_score(y, s) for s in scores[m]])) for m in MODELS}
	out = {"resamples": n_boot, "seed": seed, "patients": len(pos) + len(neg), "case_patients": len(pos),
		   "control_patients": len(neg), "samples": int(len(y)), "models": {}, "comparisons": {}}
	for m in MODELS:
		ci0 = [float(np.percentile(B0[m], 2.5)), float(np.percentile(B0[m], 97.5))]
		out["models"][m] = {"auc": obs[m], "ci95": [float(np.percentile(B[m], 2.5)), float(np.percentile(B[m], 97.5))],
							"ci95_first_seed": ci0}
		assert np.allclose(ci0, v13["holdout_intervals"]["models"][m]["ci95_by_patient"], atol=1e-12), \
			"the resamples are not those of v13"
	pairs = list(M11.FAMILY6) + [(a, b) for i, a in enumerate(MODELS) for b in MODELS[i + 1:]
								 if (a, b) not in M11.FAMILY6 and (b, a) not in M11.FAMILY6]
	rows = {}
	for a, b in pairs:
		d = B[a] - B[b]
		p = min(1.0, 2 * min(float((d <= 0).mean()), float((d >= 0).mean())))
		rows[f"{a} - {b}"] = {"difference": obs[a] - obs[b], "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))],
							  "share_of_resamples_above_zero": float((d > 0).mean()), "p_bootstrap": p,
							  "in_family_of_six": (a, b) in M11.FAMILY6}
	for (k, row), h in zip([(k, r) for k, r in rows.items() if r["in_family_of_six"]],
						   holm_bonferroni([r["p_bootstrap"] for r in rows.values() if r["in_family_of_six"]])):
		row["holm6"] = float(h)
	out["comparisons"] = rows
	out["intervals_that_exclude_zero"] = [k for k, r in rows.items() if r["ci95"][0] > 0 or r["ci95"][1] < 0]
	return out


# --------------------------------------------------------------------------- #
# 3. The other experiments
# --------------------------------------------------------------------------- #

def ablation(recs, A_full, n_train, n_val, v11):
	parts = {t: r for t, r in recs.items() if t.startswith("abl:")}
	out = M11.ablation(parts, {s: float(a) for s, a in zip(CV, A_full["quantum_vqc"])}, n_sizes=(n_train, n_val))
	out["tasks_done"] = len(parts)
	out["reported"] = {k: v11["ablation"].get(k) for k in ("arms", "vs_reference", "range_original_five",
														  "range_in_reference_sd", "two_by_two")}
	return out


def controls(recs, P, A_full, n_train, n_val, v12):
	out = {"reference": {"mean_auc": float(A_full["quantum_vqc"].mean())}, "arms": {}, "vs_reference": {},
		   "reported": {"arms": {k: {x: v[x] for x in ("mean_auc", "sd_auc")} for k, v in v12["controls"]["arms"].items()},
						"reference": v12["controls"]["reference"], "vs_reference": v12["controls"]["vs_reference"]}}
	rows = {}
	for name in CONTROLS:
		have = [s for s in CV if f"ctl:{name}:r{s[0]}:k{s[1]}" in recs]
		out["arms"][name] = {"splits": len(have)}
		if len(have) < len(CV):
			continue
		res = [recs[f"ctl:{name}:r{r}:k{k}"]["result"][name] for r, k in CV]
		assert all(x["idx"] == P["full"][f"cv:r{r}:k{k}:vqc"]["result"]["quantum_vqc"]["idx"] for x, (r, k) in zip(res, CV))
		a = np.array([x["auc"] for x in res])
		out["arms"][name].update({"mean_auc": float(a.mean()), "sd_auc": float(a.std(ddof=1)),
								  "splits_above_reference": int((a > A_full["quantum_vqc"]).sum()),
								  "splits_below_reference": int((a < A_full["quantum_vqc"]).sum())})
		if all("bloch_length" in x for x in res):
			out["arms"][name]["bloch_length_mean"] = float(np.mean([x["bloch_length"]["mean"] for x in res]))
		rows[name] = M11.corrected_test(a - A_full["quantum_vqc"], n_train, n_val)
	if len(rows) == len(CONTROLS):
		for (name, row), h in zip(rows.items(), holm_bonferroni([r["p"] for r in rows.values()])):
			row["holm2"] = float(h)
			out["vs_reference"][name] = row
	return out


def follow_up(recs, ann, pool, v12):
	S = shaped(recs, "sens")
	out = {"tasks_done": len(S), "tasks": len(MAIN)}
	if len(S) < len(MAIN):
		return out
	y, tissue = np.asarray(ann["y"]), np.asarray(ann["tissue"])
	fu = followup.mask(ann["title"], y, tissue)
	A = cv_aucs(S)
	n_val = float(np.mean([len(S[f"cv:r{r}:k{k}:vqc"]["result"]["quantum_vqc"]["idx"]) for r, k in CV]))
	n_train = float((~fu[np.asarray(pool)]).sum()) - n_val
	rows = [M11.corrected_test(A[a] - A[b], n_train, n_val) for a, b in M11.FAMILY6]
	comps = {}
	for (a, b), row, h in zip(M11.FAMILY6, rows, holm_bonferroni([r["p"] for r in rows])):
		row["holm6"], row["p_uncorrected"] = float(h), uncorrected(row)
		comps[f"{a} - {b}"] = row
	ho = {}
	for m in MODELS:
		rr = ([S[f"holdout:neural:s{s}"]["result"][m] for s in range(5)] if m in NEURAL
			  else [S[f"holdout:{HOLDOUT_PART[m]}"]["result"][m]])
		ho[m] = float(np.mean([r["auc"] for r in rr]))
	old = v12["follow_up"]["retrained"]
	out.update({"n_train_mean": n_train, "n_test_mean": n_val,
				"cv": {m: {"mean_auc": float(A[m].mean()), "sd_auc": float(A[m].std(ddof=1))} for m in MODELS},
				"comparisons": comps, "holdout": ho,
				"reported": {"cv": {m: old["cv"][m]["mean_auc"] for m in MODELS},
							 "comparisons": {k: {x: v[x] for x in ("mean_diff", "p", "holm6")} for k, v in old["comparisons"].items()},
							 "holdout": {m: old["holdout"][m]["auc"] for m in MODELS}}})
	return out


def curve_and_efficiency(recs, v11):
	out = {}
	c = {t: r for t, r in recs.items() if t.startswith("curve:")}
	out["curve"] = dict(M11.curves(c), tasks_done=len(c), reported=v11["curves"]["models"]) if len(c) == 48 else {"tasks_done": len(c)}
	e = {t: r for t, r in recs.items() if t.startswith("eff:")}
	out["efficiency"] = dict(M11.efficiency(e), tasks_done=len(e),
							 reported={k: v11["efficiency"][k] for k in ("models", "vqc_minus_mlp")}) if len(e) == 40 else {"tasks_done": len(e)}
	st = [r["stages"] for t, r in recs.items() if t.startswith("curve:f0") and t.endswith("other") and r.get("stages")]
	if st:
		out["curve"]["smallest_fraction_stages"] = {k: float(np.mean([x[k] for x in st])) for k in st[0]}
	return out


# --------------------------------------------------------------------------- #
# 5. Noise
# --------------------------------------------------------------------------- #

def noise(recs, p11, n_train, n_val):
	out = {}
	qk = [recs.get(f"noise:qk:r{r}:k{k}") for r, k in CV]
	if all(qk):
		qk = [x["result"] for x in qk]
		ref = np.array([x["levels"]["0.0"]["shots"]["None"]["auc"] for x in qk])
		rep = np.array([p11[f"cv:r{r}:k{k}:qk"]["result"]["quantum_kernel"]["auc"] for r, k in CV])
		k = {"reference_equals_reported_run": bool(np.abs(ref - rep).max() < 1e-12),
			 "max_score_difference_from_reported_run": float(max(x["max_score_difference_from_reported_run"] for x in qk)),
			 "levels": {}}
		for p in LEVELS:
			lev = {key: float(np.mean([x["levels"][p][key] for x in qk]))
				   for key in ("mean_diagonal", "median_off_diagonal", "sd_off_diagonal")}
			lev["shots"] = {}
			for s in SHOTS:
				a = np.array([x["levels"][p]["shots"][s]["auc"] for x in qk])
				lev["shots"][s] = {"mean_auc": float(a.mean()), "sd_auc": float(a.std(ddof=1))}
				if not (p == "0.0" and s == "None"):
					lev["shots"][s]["change"] = test_row(a - ref, n_train, n_val)
			k["levels"][p] = lev
		if "noise:qk:holdout" in recs:
			h = recs["noise:qk:holdout"]["result"]
			k["holdout"] = {p: {s: h["levels"][p]["shots"][s]["auc"] for s in SHOTS} for p in LEVELS}
		out["kernel"] = k
	vq = [recs.get(f"noise:vqc:r{r}:k{k}") for r, k in CV]
	if all(vq):
		vq = [x["result"] for x in vq]
		ref = np.array([x["trained_without_noise"]["0.0"]["None"]["auc"] for x in vq])
		rep = np.array([p11[f"cv:r{r}:k{k}:vqc"]["result"]["quantum_vqc"]["auc"] for r, k in CV])
		v = {"reference": {"mean_auc": float(ref.mean()), "reported_mean_auc": float(rep.mean()),
						   "largest_difference_from_reported_run": float(np.abs(ref - rep).max()),
						   "splits_within_1e-6": int((np.abs(ref - rep) < 1e-6).sum()),
						   "splits_within_0.01": int((np.abs(ref - rep) < 0.01).sum())},
			 "trained_without_noise": {}, "trained_with_noise": {}, "training": {}}
		for key, levels in (("trained_without_noise", LEVELS), ("trained_with_noise", LEVELS[1:])):
			for p in levels:
				v[key][p] = {}
				for s in SHOTS:
					a = np.array([x[key][p][s]["auc"] for x in vq])
					v[key][p][s] = {"mean_auc": float(a.mean()), "sd_auc": float(a.std(ddof=1))}
					if not (key == "trained_without_noise" and p == "0.0" and s == "None"):
						v[key][p][s]["change"] = test_row(a - ref, n_train, n_val)
		for p in LEVELS:
			v["training"][p] = {"best_epoch": float(np.mean([x["training"][p]["best_epoch"] for x in vq])),
								"stopping_auc": float(np.mean([x["training"][p]["best_val_auc"] for x in vq]))}
		hs = [recs.get(f"noise:vqc:holdout:s{s}") for s in range(5)]
		if all(hs):
			hs = [x["result"] for x in hs]
			v["holdout"] = {"trained_without_noise": {p: {s: float(np.mean([x["trained_without_noise"][p][s]["auc"] for x in hs])) for s in SHOTS} for p in LEVELS},
							"trained_with_noise": {p: {s: float(np.mean([x["trained_with_noise"][p][s]["auc"] for x in hs])) for s in SHOTS} for p in LEVELS[1:]},
							"reported": float(np.mean([p11[f"holdout:neural:s{s}"]["result"]["quantum_vqc"]["auc"] for s in range(5)]))}
		out["vqc"] = v
	out["tasks_done"] = sum(t.startswith("noise:") for t in recs)
	return out


# --------------------------------------------------------------------------- #
# The summary
# --------------------------------------------------------------------------- #

def f4(x):
	return f"{x:.4f}"


def ci(c, nd=3):
	return f"{c[0]:+.{nd}f} to {c[1]:+.{nd}f}"


def shot_name(s):
	return "exact" if s == "None" else f"{int(s):,} shots"


def summary_md(R):
	L = ["# v14 — what a second review left open: results", "",
		 "Every number is in `v14_results.json`. The reported run (v11) is unchanged. v14 was designed after the "
		 "results of v11, v12 and v13 were known; it is an additional analysis and replaces no reported number.", "",
		 f"Tasks done: {R['tasks_done']} of {R['tasks']}.", ""]
	pr = R["protocols"]
	L += ["## 1. Stages 3 to 6 inside the splits", ""]
	names = {"reported": "reported (v11)", "nested": "8–11 nested (v13)", "outer": "3–6 in the split", "full": "all nested"}
	runs = [k for k in names if k in pr["runs"]]
	if len(runs) < 3:
		L += [f"Tasks done: {pr['tasks']}.", ""]
	else:
		L += [f"Twenty-five splits of v11; corrected repeated-CV t-test with n_train = {pr['n_train_mean']:.1f} and "
			  f"n_test = {pr['n_test_mean']:.1f}; Holm over six. reported: every stage as in v11. 8–11 nested: the run of "
			  "v13. 3–6 in the split: stages 3 to 6 fitted on the training part of the split, the rest as in v11. all "
			  "nested: stages 3 to 6 and 8 to 11 fitted inside the inner splits as well.", "",
			  "Mean AUC of the 25 splits (held-out AUC in brackets; the two neural models: mean of five seeds):", "",
			  "| Model | " + " | ".join(names[k] for k in runs) + " |", "|---|" + "---|" * len(runs)]
		for m in MODELS:
			L.append(f"| {LONG[m]} | " + " | ".join(
				f"{f4(pr['runs'][k]['cv'][m]['mean_auc'])} ({f4(pr['runs'][k]['holdout'][m]['auc'])})" for k in runs) + " |")
		for key, title in (("outer - reported", "Stages 3 to 6 in the split against the reported run"),
						   ("full - nested", "All nested against stages 8 to 11 nested (v13): the effect of stages 3 to 6 when the rest is nested"),
						   ("full - reported", "All nested against the reported run")):
			if key not in pr["changes"]:
				continue
			ch = pr["changes"][key]
			L += ["", f"{title}. Change of the AUC of each model over the 25 splits:", "",
				  "| Model | Mean change | 95% CI | p | Range | Splits higher / lower |", "|---|---|---|---|---|---|"]
			for m in MODELS:
				c = ch["models"][m]
				L.append(f"| {LONG[m]} | {c['mean']:+.4f} | {ci(c['ci95'])} | {f4(c['p'])} | {c['min']:+.3f} to {c['max']:+.3f} | "
						 f"{c['higher']} / {c['lower']} |")
			L += ["", "Change of each of the six comparisons (the difference between two arms in this run minus the same "
				  "difference in the other):", "", "| Pair | Mean change | 95% CI | p |", "|---|---|---|---|"]
			for pair, c in ch["comparisons"].items():
				a, b = pair.split(" - ")
				L.append(f"| {M11.NAMES[a]} − {M11.NAMES[b]} | {c['mean']:+.4f} | {ci(c['ci95'])} | {f4(c['p'])} |")
		for k in ("outer", "full"):
			if k not in pr["runs"]:
				continue
			run = pr["runs"][k]
			L += ["", f"The six comparisons, {names[k]}:", "",
				  "| Pair | Mean diff., reported | Corrected p | Mean diff. | 95% CI | Corrected p | Holm (6) | Uncorrected p | Critical diff. | MDE 80% |",
				  "|---|---|---|---|---|---|---|---|---|---|"]
			for pair, row in run["comparisons"].items():
				a, b = pair.split(" - ")
				old = pr["runs"]["reported"]["comparisons"][pair]
				L.append(f"| {M11.NAMES[a]} − {M11.NAMES[b]} | {old['mean_diff']:+.4f} | {f4(old['p'])} | {row['mean_diff']:+.4f} | "
						 f"{ci(row['ci95'])} | {f4(row['p'])} | {f4(row['holm6'])} | {f4(row['p_uncorrected'])} | "
						 f"{row['mde50']:.3f} | {row['mde80']:.3f} |")
			L += ["", f"Smallest corrected p: {f4(run['smallest_corrected_p'])}. Below 0.05 by the uncorrected test: "
				  f"{run['uncorrected_below_0.05']} of six (reported run: {pr['runs']['reported']['uncorrected_below_0.05']})."]
		st = R["stages"]
		if "probes_complete" in st:
			L += ["", "What the stages give on the 25 training parts (mean, range):", "",
				  f"- probes without a missing value in the training part: {st['probes_complete']['mean']:.0f} "
				  f"({st['probes_complete']['min']:.0f} to {st['probes_complete']['max']:.0f}); in all 280 samples: 8,907;",
				  f"- probes kept by the variance filter: {st['probes_kept']['mean']:.0f} "
				  f"({st['probes_kept']['min']:.0f} to {st['probes_kept']['max']:.0f}); v11 keeps {st['probes_kept_v11']['mean']:.0f}; "
				  f"kept by both: {st['kept_also_in_v11']['mean']:.0f} ({st['kept_also_in_v11']['min']:.0f} to {st['kept_also_in_v11']['max']:.0f});",
				  f"- of the 16 selected probes, also selected in v11 on the same split: {st['selected_shared_with_v11']['mean']:.1f} "
				  f"({st['selected_shared_with_v11']['min']:.0f} to {st['selected_shared_with_v11']['max']:.0f});",
				  f"- values of the evaluation folds that were missing in a selected probe and took the training median: "
				  f"{st['evaluation_values_imputed']['sum']:.0f} of {st['evaluation_values']['sum']:.0f}."]
		if "inner_estimates_full" in st:
			L += ["", "All nested: what the inner validation saw (means over the 25 splits):", "",
				  "| Model | Inner AUC of the chosen setting / stopping AUC | AUC on the evaluation fold | Splits with the setting of v11 |",
				  "|---|---|---|---|"]
			for m in TUNED + NEURAL:
				t = st["inner_estimates_full"][m]
				L.append(f"| {LONG[m]} | {f4(t.get('inner_auc', t.get('stopping_auc')))} | {f4(t['outer_auc'])} | "
						 f"{t.get('splits_with_the_setting_of_the_reported_run', '–')} |")
	L.append("")

	ph = R["paired_holdout"]
	L += ["## 2. Paired comparison on the held-out set", "",
		  f"Scores of the reported run on the {ph['samples']} held-out samples of {ph['patients']} patients "
		  f"({ph['case_patients']} with cases, {ph['control_patients']} controls). {ph['resamples']} resamples of patients "
		  "within their class; in each, the AUC of both arms on the same samples (neural models: mean of five seeds).", "",
		  "| Pair | Difference in AUC | 95% CI | Resamples above zero | Bootstrap p | Holm (6) |", "|---|---|---|---|---|---|"]
	for pair, r in ph["comparisons"].items():
		a, b = pair.split(" - ")
		L.append(f"| {M11.NAMES[a]} − {M11.NAMES[b]}{'' if r['in_family_of_six'] else ' (not in the family of six)'} | "
				 f"{r['difference']:+.4f} | {ci(r['ci95'])} | {100 * r['share_of_resamples_above_zero']:.1f}% | "
				 f"{f4(r['p_bootstrap'])} | {f4(r['holm6']) if 'holm6' in r else '–'} |")
	L += ["", f"Intervals that exclude zero: {len(ph['intervals_that_exclude_zero'])} of {len(ph['comparisons'])}"
		  + (f" ({', '.join(ph['intervals_that_exclude_zero'])})" if ph["intervals_that_exclude_zero"] else "") + ".", ""]

	L += ["## 3. The other experiments with every stage inside the inner splits", ""]
	ab = R["ablation"]
	if "arms" in ab:
		L += [f"Encoding ablation ({ab['splits_complete']} splits; reference = the classifier of the all-nested run; "
			  f"check of v09's model on one split: {ab['consistency_check']}).", "",
			  "| Encoding | Mean AUC, reported | Mean AUC, all nested | Difference from the reference | 95% CI | Corrected p | Holm (4) |",
			  "|---|---|---|---|---|---|---|"]
		for a in ab["arms"]:
			v = ab.get("vs_reference", {}).get(a)
			L.append(f"| {a} | {f4(ab['reported']['arms'][a]['mean_auc'])} | {f4(ab['arms'][a]['mean_auc'])} | "
					 + (f"{v['mean_diff']:+.4f} | {ci(v['ci95'])} | {f4(v['p'])} | {f4(v['holm4'])} |" if v else "– | – | – | – |"))
		L += ["", f"Range of the five original encodings: {f4(ab['range_original_five'])}, {ab['range_in_reference_sd']:.2f} standard "
			  f"deviations of the reference (reported: {f4(ab['reported']['range_original_five'])}, "
			  f"{ab['reported']['range_in_reference_sd']:.2f}).", "",
			  "| Effect of the two-by-two design | Mean | 95% CI | Corrected p | Holm (3) | Mean, reported |", "|---|---|---|---|---|---|"]
		for k, v in ab["two_by_two"].items():
			L.append(f"| {k} | {v['mean_diff']:+.4f} | {ci(v['ci95'])} | {f4(v['p'])} | {f4(v['holm3'])} | "
					 f"{ab['reported']['two_by_two'][k]['mean_diff']:+.4f} |")
	else:
		L += [f"Encoding ablation: {ab.get('tasks_done', 0)} of 176 tasks done."]
	L.append("")
	ct = R["controls"]
	if ct["vs_reference"]:
		L += ["Control models (reference: the classifier of the all-nested run, "
			  f"{f4(ct['reference']['mean_auc'])}; reported: {f4(ct['reported']['reference']['mean_auc'])}).", "",
			  "| Control | Mean AUC, reported (v12) | Mean AUC, all nested | Difference from the reference | 95% CI | Corrected p | Holm (2) | Difference, reported |",
			  "|---|---|---|---|---|---|---|---|"]
		for name, v in ct["vs_reference"].items():
			L.append(f"| {name} | {f4(ct['reported']['arms'][name]['mean_auc'])} | {f4(ct['arms'][name]['mean_auc'])} | "
					 f"{v['mean_diff']:+.4f} | {ci(v['ci95'])} | {f4(v['p'])} | {f4(v['holm2'])} | "
					 f"{ct['reported']['vs_reference'][name]['mean_diff']:+.4f} |")
	else:
		L += [f"Control models: {ct['arms']}."]
	L.append("")
	fu = R["follow_up"]
	if "cv" in fu:
		L += [f"Without the follow-up biopsies (n_train = {fu['n_train_mean']:.1f}, n_test = {fu['n_test_mean']:.1f}).", "",
			  "| Model | CV AUC, reported (v12) | CV AUC, all nested | Held-out, reported | Held-out, all nested |", "|---|---|---|---|---|"]
		for m in MODELS:
			L.append(f"| {LONG[m]} | {f4(fu['reported']['cv'][m])} | {f4(fu['cv'][m]['mean_auc'])} | "
					 f"{f4(fu['reported']['holdout'][m])} | {f4(fu['holdout'][m])} |")
		L += ["", "| Pair | Mean diff., reported (v12) | Corrected p | Mean diff., all nested | 95% CI | Corrected p | Holm (6) |",
			  "|---|---|---|---|---|---|---|"]
		for pair, row in fu["comparisons"].items():
			a, b = pair.split(" - ")
			old = fu["reported"]["comparisons"][pair]
			L.append(f"| {M11.NAMES[a]} − {M11.NAMES[b]} | {old['mean_diff']:+.4f} | {f4(old['p'])} | {row['mean_diff']:+.4f} | "
					 f"{ci(row['ci95'])} | {f4(row['p'])} | {f4(row['holm6'])} |")
	else:
		L += [f"Without the follow-up biopsies: {fu['tasks_done']} of {fu['tasks']} tasks done."]
	L.append("")
	ce = R["curve_and_efficiency"]
	if "models" in ce["curve"]:
		c = ce["curve"]
		fr = list(c["sizes"])
		L += ["Learning curve: mean AUC on the held-out set of three subsets per size, all nested (reported run in brackets).", "",
			  "| Model | " + " | ".join(f"{100 * float(f):.0f}% ({c['sizes'][f]['n_train']})" for f in fr) + " |", "|---|" + "---|" * len(fr)]
		for m in MODELS:
			L.append(f"| {LONG[m]} | " + " | ".join(
				(f"{c['models'][m][f]['mean']:.3f} ({c['reported'][m][f]['mean']:.3f})" if f in c["models"].get(m, {}) else "–")
				for f in fr) + " |")
		if "smallest_fraction_stages" in c:
			s = c["smallest_fraction_stages"]
			L += ["", f"At the smallest size the stages are fitted on 22 samples: {s['probes_complete']:.0f} probes without a missing "
				  f"value, {s['evaluation_values_imputed']:.0f} of {s['evaluation_values']:.0f} held-out values of the selected "
				  "probes take the training median (means of three subsets)."]
	else:
		L += [f"Learning curve: {ce['curve']['tasks_done']} of 48 tasks done."]
	L.append("")
	if "models" in ce["efficiency"]:
		e = ce["efficiency"]
		L += ["Sample efficiency: 20 subsets per size, one-to-one class ratio; mean AUC on the held-out set, all nested "
			  "(reported run in brackets).", "", "| Model | 10 per class | 20 per class |", "|---|---|---|"]
		for m in ("quantum_vqc", "classical_mlp", "classical_xgb", "classical_svm", "classical_logreg"):
			L.append(f"| {LONG[m]} | " + " | ".join(
				f"{e['models'][m][n]['mean']:.3f} ({e['reported']['models'][m][n]['mean']:.3f})" for n in ("10", "20")) + " |")
		L += ["", "Classifier minus its twin: " + "; ".join(
			f"{n} per class {v['mean']:+.4f}, twin ahead on {v['mlp_ahead']} of {v['n']} subsets, Wilcoxon p {f4(v['wilcoxon_p'])} "
			f"(reported {e['reported']['vqc_minus_mlp'][n]['mean']:+.4f}, {e['reported']['vqc_minus_mlp'][n]['mlp_ahead']} of "
			f"{e['reported']['vqc_minus_mlp'][n]['n']})" for n, v in sorted(e["vqc_minus_mlp"].items(), key=lambda x: int(x[0]))) + "."]
	else:
		L += [f"Sample efficiency: {ce['efficiency']['tasks_done']} of 40 tasks done."]
	L.append("")

	L += ["## 4. The kernel arm with every state prepared once", ""]
	kc = R["kernel_cost"]
	if kc:
		t, o = kc["twice"], kc["once"]
		L += [f"Final training run ({kc['n_train']} training and {kc['n_test']} held-out samples), one thread, nothing else running; "
			  f"{kc['repeats']} measurements each, alternating; medians (range).", "",
			  "| Implementation | State preparations | The two matrices | The whole arm |", "|---|---|---|---|",
			  f"| Training states prepared for each matrix (v13) | {t['state_preparations']} | {t['median_seconds_matrices']:.2f} s "
			  f"({min(t['seconds_matrices']):.2f} to {max(t['seconds_matrices']):.2f}) | {t['median_seconds_arm']:.2f} s "
			  f"({min(t['seconds_arm']):.2f} to {max(t['seconds_arm']):.2f}) |",
			  f"| Every state prepared once | {o['state_preparations']} | {o['median_seconds_matrices']:.2f} s "
			  f"({min(o['seconds_matrices']):.2f} to {max(o['seconds_matrices']):.2f}) | {o['median_seconds_arm']:.2f} s "
			  f"({min(o['seconds_arm']):.2f} to {max(o['seconds_arm']):.2f}) |", "",
			  f"Classical twin: {kc['classical_twin_seconds']:.2f} s. Whole arm over the twin: {t['median_seconds_arm'] / kc['classical_twin_seconds']:.1f} "
			  f"and {o['median_seconds_arm'] / kc['classical_twin_seconds']:.1f}. Reported run: {kc['reported_run_seconds']:.0f} s. "
			  f"AUC {f4(o['auc'])} in both; largest difference of a held-out score from the reported run: "
			  f"{max(t['max_score_difference'], o['max_score_difference']):.1e}.", ""]

	L += ["## 5. Gate noise, readout errors and shots", "",
		  "Noise of strength p: a two-qubit depolarising channel with probability p after every CNOT, a one-qubit one with "
		  "p / 10 after every one-qubit gate, every measured bit flipped with probability p. Data, splits, seeds and training "
		  "of the reported run. Mean AUC of the 25 splits.", ""]
	nz = R["noise"]
	if "kernel" in nz:
		k = nz["kernel"]
		L += [f"Quantum kernel (without noise and with exact entries the arm is the one of the reported run: "
			  f"{k['reference_equals_reported_run']}):", "",
			  "| p | Mean diagonal entry | Median off-diagonal entry | " + " | ".join(shot_name(s) for s in SHOTS) + " |",
			  "|---|---|---|" + "---|" * len(SHOTS)]
		for p in LEVELS:
			lev = k["levels"][p]
			L.append(f"| {p} | {lev['mean_diagonal']:.4f} | {lev['median_off_diagonal']:.4f} | "
					 + " | ".join(f4(lev["shots"][s]["mean_auc"]) for s in SHOTS) + " |")
		L += ["", "Change against the arm without noise and with exact entries (95% CI, corrected p):", "",
			  "| p | " + " | ".join(shot_name(s) for s in SHOTS) + " |", "|---|" + "---|" * len(SHOTS)]
		for p in LEVELS:
			L.append(f"| {p} | " + " | ".join(
				(f"{c['mean']:+.4f} ({ci(c['ci95'])}; {f4(c['p'])})" if (c := k["levels"][p]["shots"][s].get("change")) else "–")
				for s in SHOTS) + " |")
		if "holdout" in k:
			L += ["", "Held-out set: " + "; ".join(f"p = {p}: " + ", ".join(f"{shot_name(s)} {f4(k['holdout'][p][s])}" for s in SHOTS)
												  for p in LEVELS) + "."]
		L.append("")
	if "vqc" in nz:
		v = nz["vqc"]
		r = v["reference"]
		L += [f"Variational classifier. Trained without noise through the density-matrix simulation it reaches {f4(r['mean_auc'])} "
			  f"(reported run, PennyLane's state-vector circuit: {f4(r['reported_mean_auc'])}; largest difference on a split "
			  f"{r['largest_difference_from_reported_run']:.4f}; {r['splits_within_1e-6']} of 25 splits equal to six decimals).", ""]
		for key, title, levels in (("trained_without_noise", "Trained without noise, run with noise", LEVELS),
								   ("trained_with_noise", "Trained and run with noise", LEVELS[1:])):
			L += [f"{title}:", "", "| p | " + " | ".join(shot_name(s) for s in SHOTS) + " |", "|---|" + "---|" * len(SHOTS)]
			for p in levels:
				L.append(f"| {p} | " + " | ".join(
					f4(v[key][p][s]["mean_auc"]) + (f" ({c['mean']:+.4f}; {ci(c['ci95'])}; {f4(c['p'])})"
													if (c := v[key][p][s].get("change")) else "") for s in SHOTS) + " |")
			L.append("")
		L += ["In brackets: change against the classifier trained and run without noise, 95% CI, corrected p.", ""]
		if "holdout" in v:
			h = v["holdout"]
			L += [f"Held-out set, mean of five seeds (reported {f4(h['reported'])}): trained without noise "
				  + "; ".join(f"p = {p}: {f4(h['trained_without_noise'][p]['None'])}" for p in LEVELS)
				  + ". Trained with noise " + "; ".join(f"p = {p}: {f4(h['trained_with_noise'][p]['None'])}" for p in LEVELS[1:]) + ".", ""]
	if "kernel" not in nz and "vqc" not in nz:
		L += [f"{nz['tasks_done']} of 56 tasks done.", ""]
	return "\n".join(L) + "\n"


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--out", required=True)
	args = ap.parse_args()
	out = Path(args.out)
	if not out.is_absolute():
		out = _THIS / out
	recs = load(out)
	p11, p13 = load(_ROOT / "v11" / "results"), load(_ROOT / "v13" / "results")
	v11 = json.loads((_ROOT / "v11" / "results" / "v11_results.json").read_text(encoding="utf-8"))
	v12 = json.loads((_ROOT / "v12" / "results" / "v12_results.json").read_text(encoding="utf-8"))
	v13 = json.loads((_ROOT / "v13" / "results" / "v13_results.json").read_text(encoding="utf-8"))
	sp = json.loads((_ROOT / "v11" / "results" / "splits.json").read_text())
	pool, ann = sp["splits"]["pool"], sp["samples"]
	M11.POOL = list(pool)

	P = {"reported": {t: r for t, r in p11.items() if t.startswith(("cv:", "holdout:"))},
		 "nested": shaped(p13, "nest"), "outer": shaped(recs, "outer"), "full": shaped(recs, "full")}
	prot, A = protocols(P, ann)
	n_tr, n_va = prot.get("n_train_mean"), prot.get("n_test_mean")
	run = json.loads((out / "run_info.json").read_text()) if (out / "run_info.json").exists() else {}
	R = {"tasks_done": len(recs), "tasks": run.get("tasks", 620), "protocols": prot,
		 "stages": stage_statistics(recs, P),
		 "paired_holdout": paired_holdout(p11, ann, v13),
		 "ablation": ablation(recs, A["full"], n_tr, n_va, v11) if "full" in A else {"tasks_done": sum(t.startswith("abl:") for t in recs)},
		 "controls": controls(recs, P, A["full"], n_tr, n_va, v12) if "full" in A else {"arms": "the all-nested run is not complete", "vs_reference": {}},
		 "follow_up": follow_up(recs, ann, pool, v12),
		 "curve_and_efficiency": curve_and_efficiency(recs, v11),
		 "kernel_cost": recs["cost:kernel"]["result"] if "cost:kernel" in recs else None,
		 "noise": noise(recs, p11, n_tr or 179.2, n_va or 44.8),
		 "checks": {t: recs[t]["result"] for t in ("check:stages", "check:noise") if t in recs},
		 "runtime_hours_of_tasks": float(sum(r["runtime_s"] for r in recs.values()) / 3600)}
	(out / "v14_results.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
	(out / "SUMMARY.md").write_text(summary_md(R), encoding="utf-8")
	if (out / "code_snapshot").is_dir():
		shutil.copy2(Path(__file__).resolve(), out / "code_snapshot" / "summarise.py")
	print(f"{len(recs)} task files; wrote v14_results.json and SUMMARY.md in {out}")


if __name__ == "__main__":
	main()
