"""Statistics of v12 and its summary.

  python summarise.py --out results

Reads results/parts (v12) and ../v11/results (the reported run, which v12
does not change). Writes results/v12_results.json and results/SUMMARY.md.

1. Controls. Each control against the classifier of the main experiment on
   the same 25 splits, with the corrected repeated-CV t-test of v11's merge.py
   and Holm over the two contrasts.
2. Kernel matrices. Agreement with the reported run, then the off-diagonal
   entries and the spectrum of the quantum kernel and of the classical RBF
   kernel of the same split.
3. Selected probes. How stable the choice of 16 probes is across the splits.
4. Follow-up biopsies. The main experiment without the 84 follow-up
   biopsies of the mycophenolate study (followup.py), in two ways: retrained,
   on the same splits with those samples removed from both sides (tasks
   sens:...), and re-scored, where the stored out-of-fold scores of v11 are
   evaluated without them and the models are those trained with them.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np

_THIS = Path(__file__).resolve().parent
_ROOT = _THIS.parent
sys.path.insert(0, str(_THIS))
sys.path.insert(0, str(_ROOT / "v11"))
import followup  # noqa: E402
import merge as M11  # noqa: E402  (corrected_test, model names, the family of six)
from shared.stats_utils import holm_bonferroni  # noqa: E402

V11_RESULTS = _ROOT / "v11" / "results"
CONTROLS = ["no_entangler", "random_projection"]
CONTROL_NAMES = {"no_entangler": "Circuit without the entangling ring",
				 "random_projection": "Random projection in place of the circuit"}
CV = [(r, k) for r in range(5) for k in range(5)]


def load(out: Path):
	parts = {}
	for f in sorted((out / "parts").glob("*.json")):
		rec = json.loads(f.read_text())
		parts[rec["task"]] = rec["result"]
	return parts


def spread(values):
	v = np.asarray(values, float)
	return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


# --------------------------------------------------------------------------- #

def controls(p12, p11, n_train, n_val):
	ref = {s: p11[f"cv:r{s[0]}:k{s[1]}:vqc"]["quantum_vqc"] for s in CV}
	twin = np.array([p11[f"cv:r{r}:k{k}:other"]["classical_mlp"]["auc"] for r, k in CV])
	A_ref = np.array([ref[s]["auc"] for s in CV])
	out = {"reference": {"mean_auc": float(A_ref.mean()), "sd_auc": float(A_ref.std(ddof=1))},
		   "classical_twin": {"mean_auc": float(twin.mean()), "sd_auc": float(twin.std(ddof=1))},
		   "arms": {}, "vs_reference": {}}
	chk = p12.get("ctl:reference:r0:k0")
	if chk:
		c = chk["reference"]
		out["consistency_check"] = {
			"v12_reference_r0k0": c["auc"], "v11_vqc_r0k0": ref[(0, 0)]["auc"],
			"auc_identical": c["auc"] == ref[(0, 0)]["auc"],
			"scores_identical": c["scores"] == ref[(0, 0)]["scores"],
			"bloch_length_trained_reference_r0k0": c.get("bloch_length")}
	rows = {}
	for name in CONTROLS:
		have = [s for s in CV if f"ctl:{name}:r{s[0]}:k{s[1]}" in p12]
		out["arms"][name] = {"splits": len(have)}
		if len(have) < len(CV):
			continue
		res = [p12[f"ctl:{name}:r{r}:k{k}"][name] for r, k in CV]
		assert all(x["idx"] == ref[s]["idx"] for x, s in zip(res, CV)), "splits differ from v11"
		A = np.array([x["auc"] for x in res])
		out["arms"][name].update({
			"mean_auc": float(A.mean()), "sd_auc": float(A.std(ddof=1)),
			"min_auc": float(A.min()), "max_auc": float(A.max()),
			"splits_above_reference": int((A > A_ref).sum()),
			"splits_below_reference": int((A < A_ref).sum()),
			"mean_best_epoch": float(np.mean([x["best_epoch"] for x in res])),
			"aucs": {f"r{r}k{k}": float(a) for (r, k), a in zip(CV, A)}})
		if all("bloch_length" in x for x in res):
			out["arms"][name]["bloch_length"] = {
				"mean": float(np.mean([x["bloch_length"]["mean"] for x in res])),
				"min": float(min(x["bloch_length"]["min"] for x in res)),
				"max": float(max(x["bloch_length"]["max"] for x in res))}
		rows[name] = M11.corrected_test(A - A_ref, n_train, n_val)
	if len(rows) == len(CONTROLS):
		for (name, row), h in zip(rows.items(), holm_bonferroni([r["p"] for r in rows.values()])):
			row["holm2"] = float(h)
			out["vs_reference"][name] = row
	return out


def kernel(p12):
	have = {t: r for t, r in p12.items() if t.startswith("kernel:")}
	cv = [have[f"kernel:r{r}:k{k}"] for r, k in CV if f"kernel:r{r}:k{k}" in have]
	out = {"splits": len(cv), "haar_mean_fidelity_6_qubits": 1.0 / 64}
	if not cv:
		return out
	every = cv + ([have["kernel:holdout"]] if "kernel:holdout" in have else [])
	out["agreement_with_reported_run"] = {
		"matrices": len(every),
		"entries_checked_against_circuit": int(sum(x["entries_checked"] for x in every)),
		"max_entry_difference": float(max(x["max_entry_difference"] for x in every)),
		"max_score_difference": float(max(x["max_score_difference"] for x in every)),
		"auc_identical_in_all": bool(all(x["auc_recomputed"] == x["auc_stored"] for x in every))}

	def summary(items, which):
		s = {}
		for key in ("mean", "sd", "median", "q05", "q95", "max", "share_below_0.1", "share_above_0.5"):
			s["offdiag_" + key] = spread([x[which]["offdiag"][key] for x in items])
		for key in ("mean_case_case", "mean_control_control", "mean_case_control",
					"largest_eigenvalue_share", "participation_ratio",
					"n_eigenvalues_for_90", "n_eigenvalues_for_99", "smallest_eigenvalue"):
			s[key] = spread([x[which][key] for x in items])
		s["largest_eigenvalue"] = spread([x[which]["eigenvalues"][0] for x in items])
		s["second_eigenvalue"] = spread([x[which]["eigenvalues"][1] for x in items])
		s["median_eigenvalue"] = spread([float(np.median(x[which]["eigenvalues"])) for x in items])
		return s

	out["cv"] = {"n_train": spread([x["n_train"] for x in cv]),
				 "quantum": summary(cv, "quantum"), "rbf": summary(cv, "rbf"),
				 "quantum_original_interval": summary(cv, "quantum_original_interval"),
				 "rbf_gamma_settings": dict(Counter(str(x["rbf"]["gamma_setting"]) for x in cv)),
				 "quantum_C": dict(Counter(str(x["C"]) for x in cv))}
	if "kernel:holdout" in have:
		h = have["kernel:holdout"]
		out["holdout"] = {"n_train": h["n_train"], "C": h["C"],
						  "quantum": summary([h], "quantum"), "rbf": summary([h], "rbf"),
						  "quantum_original_interval": summary([h], "quantum_original_interval")}
	return out


def probes(p12):
	if "probes" not in p12:
		return {}
	sp = p12["probes"]["splits"]
	names = [f"r{r}k{k}" for r, k in CV]
	sets = [set(sp[n]["probes"]) for n in names]
	gene = {}
	for n in sp:
		gene.update(dict(zip(sp[n]["probes"], sp[n]["genes"])))
	freq = Counter(p for s in sets for p in s)
	pairs = list(combinations(range(len(sets)), 2))
	inter = [len(sets[i] & sets[j]) for i, j in pairs]
	jac = [len(sets[i] & sets[j]) / len(sets[i] | sets[j]) for i, j in pairs]
	final = set(sp["holdout"]["probes"])
	with_final = [len(s & final) for s in sets]
	counts = Counter(freq.values())
	return {
		"splits": len(sets), "probes_per_split": 16,
		"all_match_reported_features": bool(all(sp[n]["matches_reported_features"] for n in sp)),
		"distinct_probes": len(freq),
		"selected_in_all_25": sum(1 for v in freq.values() if v == 25),
		"selected_in_20_or_more": sum(1 for v in freq.values() if v >= 20),
		"selected_in_13_or_more": sum(1 for v in freq.values() if v >= 13),
		"selected_once": sum(1 for v in freq.values() if v == 1),
		"splits_per_probe_histogram": {str(k): counts[k] for k in sorted(counts)},
		"pairwise_shared_probes": spread(inter),
		"pairwise_jaccard": spread(jac),
		"shared_with_final_training_run": spread(with_final),
		"final_training_run": [{"probe": p, "gene": g, "f": f, "cv_splits": freq.get(p, 0)}
							   for p, g, f in zip(sp["holdout"]["probes"], sp["holdout"]["genes"], sp["holdout"]["f"])],
		"most_frequent": [{"probe": p, "gene": gene.get(p, ""), "cv_splits": c,
						   "in_final_training_run": p in final}
						  for p, c in sorted(freq.items(), key=lambda x: (-x[1], x[0]))[:30]],
	}


def tissue_rule(y, tissue, train, idx):
	"""Score of the rule that knows only the tissue: the case fraction of the
	sample's tissue in the training part."""
	frac = {t: y[train][tissue[train] == t].mean() for t in np.unique(tissue)}
	return np.array([frac[tissue[i]] for i in idx])


def pooled_by_repeat(y, tissue, per, model, pool, drop=None, train_drop=None):
	"""Out-of-fold scores of a repeat taken together (as in v11's per-tissue
	table): AUC over all tissues and over skin, mean of the five repeats.
	drop: samples left out of the scoring; train_drop: samples left out of the
	training part of the tissue rule."""
	res = defaultdict(list)
	for r in range(5):
		idx, sc = [], []
		for k in range(5):
			ii = np.asarray(per["quantum_vqc"][(r, k)]["idx"])
			if model == "tissue_only":
				fold = np.asarray(per["fold_all"][(r, k)])
				train = np.setdiff1d(pool, fold)
				if train_drop is not None:
					train = train[~train_drop[train]]
				s = tissue_rule(y, tissue, train, ii)
			else:
				assert per[model][(r, k)]["idx"] == ii.tolist()
				s = np.asarray(per[model][(r, k)]["scores"])
			idx.append(ii); sc.append(s)
		idx, sc = np.concatenate(idx), np.concatenate(sc)
		keep = np.ones(len(idx), bool) if drop is None else ~drop[idx]
		skin = tissue[idx] == "skin"
		res["all_tissues"].append(M11.auc_or_nan(y[idx][keep], sc[keep]))
		res["skin"].append(M11.auc_or_nan(y[idx][keep & skin], sc[keep & skin]))
	return {k: float(np.mean(v)) for k, v in res.items()}


def six_comparisons(A, n_train, n_val, A_all):
	rows = [M11.corrected_test(A[a] - A[b], n_train, n_val) for a, b in M11.FAMILY6]
	out = {}
	for (a, b), row, h in zip(M11.FAMILY6, rows, holm_bonferroni([r["p"] for r in rows])):
		row["holm6"] = float(h)
		row["mean_diff_all_samples"] = float((A_all[a] - A_all[b]).mean())
		out[f"{a} - {b}"] = row
	return out


def follow_up(p11, p12, ann, pool, test, n_train, n_val):
	y = np.asarray(ann["y"])
	tissue = np.asarray(ann["tissue"])
	fu = followup.mask(ann["title"], y, tissue)
	pool, test = np.asarray(pool), np.asarray(test)
	out = {"rule": followup.FOLLOW_UP.pattern,
		   "follow_up_samples": int(fu.sum()), "in_training_pool": int(fu[pool].sum()),
		   "in_held_out_set": int(fu[test].sum()),
		   "baseline_biopsies_kept": followup.N_BASELINE,
		   "cases_all": int((y == 1).sum()), "cases_without_follow_up": int(((y == 1) & ~fu).sum()),
		   "controls": int((y == 0).sum()),
		   "skin_cases_all": int(((y == 1) & (tissue == "skin")).sum()),
		   "skin_cases_without_follow_up": int(((y == 1) & ~fu & (tissue == "skin")).sum()),
		   "pool_without_follow_up": int((~fu[pool]).sum()), "held_out_without_follow_up": int((~fu[test]).sum())}

	# ---- the reported run, and its scores without the follow-up biopsies ----
	per = defaultdict(dict)
	for r, k in CV:
		for part in ("vqc", "other", "qk"):
			for m, res in p11[f"cv:r{r}:k{k}:{part}"].items():
				per[m][(r, k)] = res
		per["fold_all"][(r, k)] = per["quantum_vqc"][(r, k)]["idx"]
	A_all, A_sub, kept = {}, {}, []
	for m in M11.MODELS:
		a, b = [], []
		for s in CV:
			idx, sc = np.asarray(per[m][s]["idx"]), np.asarray(per[m][s]["scores"])
			keep = ~fu[idx]
			a.append(M11.auc_or_nan(y[idx], sc))
			b.append(M11.auc_or_nan(y[idx][keep], sc[keep]))
			assert abs(a[-1] - per[m][s]["auc"]) < 1e-12, "stored AUC not reproduced"
			if m == M11.MODELS[0]:
				kept.append((int((y[idx] == 1).sum()), int(((y[idx] == 1) & keep).sum()), int((y[idx] == 0).sum())))
		A_all[m], A_sub[m] = np.array(a), np.array(b)
	assert not any(np.isnan(v).any() for v in A_sub.values())
	out["evaluation_folds"] = {"cases": spread([c for c, _, _ in kept]),
							   "cases_without_follow_up": spread([c for _, c, _ in kept]),
							   "controls": spread([c for _, _, c in kept])}
	out["all_samples"] = {
		"cv": {m: {"mean_auc": float(A_all[m].mean()), "sd_auc": float(A_all[m].std(ddof=1))} for m in M11.MODELS},
		"pooled": {m: pooled_by_repeat(y, tissue, per, m, pool) for m in M11.MODELS + ["tissue_only"]}}
	out["rescored"] = {
		"cv": {m: {"mean_auc": float(A_sub[m].mean()), "sd_auc": float(A_sub[m].std(ddof=1)),
				   "mean_change": float((A_sub[m] - A_all[m]).mean())} for m in M11.MODELS},
		# The models and their training sets are those of v11, so the correction
		# factor of v11 is kept.
		"comparisons": six_comparisons(A_sub, n_train, n_val, A_all),
		"pooled": {m: pooled_by_repeat(y, tissue, per, m, pool, drop=fu) for m in M11.MODELS + ["tissue_only"]}}

	def held_out(parts, prefix, keep):
		res = defaultdict(list)
		for task in [f"{prefix}:neural:s{s}" for s in range(5)] + [f"{prefix}:classical", f"{prefix}:qk"]:
			if task not in parts:
				return None
			for m, x in parts[task].items():
				idx, sc = np.asarray(x["idx"]), np.asarray(x["scores"])
				k = keep(idx)
				res[m].append(M11.auc_or_nan(y[idx][k], sc[k]))
		return {m: {"auc": float(np.mean(v)), "runs": len(v)} for m, v in res.items()}

	out["all_samples"]["holdout"] = held_out(p11, "holdout", lambda idx: np.ones(len(idx), bool))
	out["rescored"]["holdout"] = held_out(p11, "holdout", lambda idx: ~fu[idx])
	out["holdout_set"] = {"cases": int((y[test] == 1).sum()),
						  "cases_without_follow_up": int(((y[test] == 1) & ~fu[test]).sum()),
						  "controls": int((y[test] == 0).sum())}

	# ---- retrained without the follow-up biopsies (tasks sens:...) ----------
	need = [f"sens:r{r}:k{k}:{w}" for r, k in CV for w in ("vqc", "other", "qk")]
	rt = {"cv_tasks": len(need), "cv_tasks_done": sum(t in p12 for t in need)}
	out["retrained"] = rt
	if rt["cv_tasks_done"] == len(need):
		per2 = defaultdict(dict)
		for r, k in CV:
			full = np.asarray(per["fold_all"][(r, k)])
			expect = full[~fu[full]].tolist()
			for w in ("vqc", "other", "qk"):
				for m, res in p12[f"sens:r{r}:k{k}:{w}"].items():
					assert res["idx"] == expect, "split differs from the reported run without the follow-up biopsies"
					per2[m][(r, k)] = res
			per2["fold_all"][(r, k)] = per["fold_all"][(r, k)]
		A = {m: np.array([per2[m][s]["auc"] for s in CV]) for m in M11.MODELS}
		n_val2 = float(np.mean([len(per2["quantum_vqc"][s]["idx"]) for s in CV]))
		n_train2 = float((~fu[pool]).sum()) - n_val2
		rt.update({
			"n_train_mean": n_train2, "n_test_mean": n_val2,
			"cv": {m: {"mean_auc": float(A[m].mean()), "sd_auc": float(A[m].std(ddof=1)),
					   "min_auc": float(A[m].min()), "max_auc": float(A[m].max()),
					   "mean_change": float((A[m] - A_all[m]).mean()),
					   "aucs": {f"r{r}k{k}": float(v) for (r, k), v in zip(CV, A[m])}} for m in M11.MODELS},
			"comparisons": six_comparisons(A, n_train2, n_val2, A_all),
			"pooled": {m: pooled_by_repeat(y, tissue, per2, m, pool, train_drop=fu)
					   for m in M11.MODELS + ["tissue_only"]},
			"holdout": held_out(p12, "sens:holdout", lambda idx: np.ones(len(idx), bool))})
		if "sens:holdout:qk" in p12:
			assert p12["sens:holdout:qk"]["quantum_kernel"]["idx"] == test[~fu[test]].tolist()
	return out


# --------------------------------------------------------------------------- #

def f4(x):
	return f"{x:.4f}"


def summary_md(R):
	L = ["# v12 — controls and diagnostics for the corrected protocol: results", "",
		 "Every number is in `v12_results.json`. The reported run (v11) is unchanged.", ""]
	c = R["controls"]
	L += ["## 1. Control models", "",
		  f"Twenty-five splits of v11, corrected repeated-CV t-test with n_train = {R['n_train_mean']:.1f} and "
		  f"n_test = {R['n_test_mean']:.1f}, Holm over the two contrasts.", ""]
	if "consistency_check" in c:
		k = c["consistency_check"]
		L += [f"Consistency check: the unmodified model through v12's path gives {k['v12_reference_r0k0']:.6f} on "
			  f"split r0k0; v11 has {k['v11_vqc_r0k0']:.6f}. AUC identical: {k['auc_identical']}; "
			  f"scores identical: {k['scores_identical']}.", ""]
		b, nb = k.get("bloch_length_trained_reference_r0k0"), c["arms"].get("no_entangler", {}).get("bloch_length")
		if b and nb:
			L += [f"Length of a qubit's Bloch vector at the readout, trained models on the evaluation samples: without the "
				  f"ring {nb['min']:.6f} to {nb['max']:.6f} over the 25 splits (1 = not entangled); with the ring, on the "
				  f"one split where the classifier was trained again, mean {b['mean']:.3f} ({b['min']:.3f} to {b['max']:.3f}).", ""]
	L += ["| Model | Mean AUC | SD | Diff. vs classifier | 95% CI | p | Holm (2) | MDE 80% | Splits above / below |",
		  "|---|---|---|---|---|---|---|---|---|",
		  f"| Variational classifier (v11) | {f4(c['reference']['mean_auc'])} | {f4(c['reference']['sd_auc'])} | reference | | | | | |"]
	for name in CONTROLS:
		a, v = c["arms"].get(name, {}), c["vs_reference"].get(name)
		if not v:
			L.append(f"| {CONTROL_NAMES[name]} | {a.get('splits', 0)} of 25 splits done | | | | | | | |")
			continue
		L.append(f"| {CONTROL_NAMES[name]} | {f4(a['mean_auc'])} | {f4(a['sd_auc'])} | {v['mean_diff']:+.4f} | "
				 f"{v['ci95'][0]:+.3f} to {v['ci95'][1]:+.3f} | {f4(v['p'])} | {f4(v['holm2'])} | {v['mde80']:.3f} | "
				 f"{a['splits_above_reference']} / {a['splits_below_reference']} |")
	L += [f"| Classical twin (v11), for orientation | {f4(c['classical_twin']['mean_auc'])} | {f4(c['classical_twin']['sd_auc'])} | | | | | | |", ""]

	k = R["kernel"]
	L += ["## 2. Kernel matrices", ""]
	if "agreement_with_reported_run" in k:
		g = k["agreement_with_reported_run"]
		L += [f"{g['matrices']} matrices. {g['entries_checked_against_circuit']} entries compared with v06's circuit: "
			  f"largest difference {g['max_entry_difference']:.1e}. The support-vector machine of the reported run, "
			  f"refitted on these matrices, gives the stored scores to within {g['max_score_difference']:.1e}; "
			  f"AUC identical in all: {g['auc_identical_in_all']}.", "",
			  "Mean over the 25 training matrices of the cross-validation (range in brackets); the diagonal is 1. "
			  "The last column is the quantum kernel of the same samples with the inputs in [0, π], the interval of the "
			  "original protocol; no model was fitted on it.", "",
			  "| Quantity | Quantum kernel | RBF kernel of the same split | Quantum kernel, inputs in [0, π] |", "|---|---|---|---|"]
		rows = [("Off-diagonal entries, mean", "offdiag_mean", 4), ("Off-diagonal entries, SD", "offdiag_sd", 4),
				("Off-diagonal entries, median", "offdiag_median", 4), ("Off-diagonal entries, 95th percentile", "offdiag_q95", 4),
				("Share of off-diagonal entries below 0.1", "offdiag_share_below_0.1", 3),
				("Mean entry, case with case", "mean_case_case", 4), ("Mean entry, control with control", "mean_control_control", 4),
				("Mean entry, case with control", "mean_case_control", 4),
				("Largest eigenvalue", "largest_eigenvalue", 1), ("Second eigenvalue", "second_eigenvalue", 2),
				("Median eigenvalue", "median_eigenvalue", 4), ("Smallest eigenvalue", "smallest_eigenvalue", 4),
				("Share of the trace in the largest eigenvalue", "largest_eigenvalue_share", 3),
				("Participation ratio of the spectrum", "participation_ratio", 1),
				("Eigenvalues that hold 90% of the trace", "n_eigenvalues_for_90", 0)]
		for label, key, nd in rows:
			q, r, o = k["cv"]["quantum"][key], k["cv"]["rbf"][key], k["cv"]["quantum_original_interval"][key]
			L.append(f"| {label} | {q['mean']:.{nd}f} ({q['min']:.{nd}f} to {q['max']:.{nd}f}) | "
					 f"{r['mean']:.{nd}f} ({r['min']:.{nd}f} to {r['max']:.{nd}f}) | "
					 f"{o['mean']:.{nd}f} ({o['min']:.{nd}f} to {o['max']:.{nd}f}) |")
		L += ["", f"Training matrices of {k['cv']['n_train']['min']:.0f} to {k['cv']['n_train']['max']:.0f} samples. "
			  f"Two random six-qubit states have a mean fidelity of 1/64 = {1/64:.4f}. "
			  f"Width of the RBF kernel chosen in the splits: {k['cv']['rbf_gamma_settings']}.", ""]
		if "holdout" in k:
			h = k["holdout"]
			L += [f"Final training run ({h['n_train']} samples): off-diagonal mean {h['quantum']['offdiag_mean']['mean']:.4f} "
				  f"(RBF {h['rbf']['offdiag_mean']['mean']:.4f}; inputs in [0, π] "
				  f"{h['quantum_original_interval']['offdiag_mean']['mean']:.4f}), participation ratio "
				  f"{h['quantum']['participation_ratio']['mean']:.1f} (RBF {h['rbf']['participation_ratio']['mean']:.1f}; "
				  f"inputs in [0, π] {h['quantum_original_interval']['participation_ratio']['mean']:.1f}).", ""]

	p = R["probes"]
	L += ["## 3. Selected probes", ""]
	if p:
		L += [f"Sixteen probes per split, 25 splits; the probes are those of the reported run: {p['all_match_reported_features']}.", "",
			  "| Quantity | Value |", "|---|---|",
			  f"| Distinct probes selected in at least one split | {p['distinct_probes']} |",
			  f"| Selected in all 25 splits | {p['selected_in_all_25']} |",
			  f"| Selected in 20 or more | {p['selected_in_20_or_more']} |",
			  f"| Selected in 13 or more | {p['selected_in_13_or_more']} |",
			  f"| Selected in one split only | {p['selected_once']} |",
			  f"| Probes shared by two splits, mean (range) | {p['pairwise_shared_probes']['mean']:.1f} ({p['pairwise_shared_probes']['min']:.0f} to {p['pairwise_shared_probes']['max']:.0f}) of 16 |",
			  f"| Jaccard index of two splits, mean (range) | {p['pairwise_jaccard']['mean']:.3f} ({p['pairwise_jaccard']['min']:.3f} to {p['pairwise_jaccard']['max']:.3f}) |",
			  f"| Shared with the 16 of the final training run, mean (range) | {p['shared_with_final_training_run']['mean']:.1f} ({p['shared_with_final_training_run']['min']:.0f} to {p['shared_with_final_training_run']['max']:.0f}) |",
			  "", "The 16 probes of the final training run, strongest first:", "",
			  "| Probe | Gene symbol | F | Selected in CV splits (of 25) |", "|---|---|---|---|"]
		L += [f"| {x['probe']} | {x['gene'] or '–'} | {x['f']:.1f} | {x['cv_splits']} |" for x in p["final_training_run"]]
		L += ["", "The gene symbols are those of the platform table of GEO (GPL6480); a probe without a symbol has none there.", ""]

	s = R["follow_up"]
	rt, rs, al = s["retrained"], s["rescored"], s["all_samples"]
	done = "cv" in rt
	L += ["## 4. Without the follow-up biopsies", "",
		  f"The mycophenolate study contributes {s['baseline_biopsies_kept']} skin biopsies taken before the treatment and "
		  f"{s['follow_up_samples']} taken 6 to 24 months later ({s['in_training_pool']} in the training pool, "
		  f"{s['in_held_out_set']} in the held-out set). The follow-up biopsies are every sample that can have been taken "
		  f"under that treatment; the metadata do not allow a narrower list. Without them the cases are "
		  f"{s['cases_without_follow_up']} instead of {s['cases_all']} (skin cases {s['skin_cases_without_follow_up']} "
		  f"instead of {s['skin_cases_all']}), the controls stay {s['controls']}, the training pool has "
		  f"{s['pool_without_follow_up']} samples and the held-out set {s['held_out_without_follow_up']}.", "",
		  "- **Retrained**: the main experiment of v11 on the same 25 splits and the same held-out split, with the follow-up "
		  "biopsies removed from both sides; same code, seeds and tuning. Stages 3 to 6 stay as in v11.",
		  "- **Re-scored**: the models of v11, trained with the follow-up biopsies, scored on the other samples only.", ""]
	if not done:
		L += [f"Retrained: {rt['cv_tasks_done']} of {rt['cv_tasks']} cross-validation tasks done.", ""]
	L += ["| Model | CV AUC, all samples (v11) | CV AUC, retrained without | CV AUC, re-scored without | "
		  "Held-out, all | Held-out, retrained | Held-out, re-scored |", "|---|---|---|---|---|---|---|"]
	ho_a, ho_s, ho_t = al["holdout"], rs["holdout"], (rt.get("holdout") if done else None)
	for m in M11.MODELS:
		c = f"{f4(rt['cv'][m]['mean_auc'])} ± {f4(rt['cv'][m]['sd_auc'])}" if done else "–"
		h = f4(ho_t[m]["auc"]) if ho_t else "–"
		L.append(f"| {M11.NAMES[m]} | {f4(al['cv'][m]['mean_auc'])} ± {f4(al['cv'][m]['sd_auc'])} | {c} | "
				 f"{f4(rs['cv'][m]['mean_auc'])} ± {f4(rs['cv'][m]['sd_auc'])} | "
				 f"{f4(ho_a[m]['auc'])} | {h} | {f4(ho_s[m]['auc'])} |")
	hs = s["holdout_set"]
	L += ["", "CV AUC: mean ± SD of the 25 per-split values. Held-out set: "
		  f"{hs['cases']} cases and {hs['controls']} controls, {hs['cases_without_follow_up']} cases without the follow-up "
		  "biopsies; the two neural models are the mean of five seeds.", ""]

	def comparisons(rows, title):
		out = [title, "", "| Pair | Mean diff., all samples | Mean diff., without | 95% CI | p | Holm (6) | MDE 80% |",
			   "|---|---|---|---|---|---|---|"]
		for pair, row in rows.items():
			a, b = pair.split(" - ")
			out.append(f"| {M11.NAMES[a]} − {M11.NAMES[b]} | {row['mean_diff_all_samples']:+.4f} | {row['mean_diff']:+.4f} | "
					   f"{row['ci95'][0]:+.3f} to {row['ci95'][1]:+.3f} | {f4(row['p'])} | {f4(row['holm6'])} | {row['mde80']:.3f} |")
		return out + [""]

	if done:
		L += comparisons(rt["comparisons"], f"The six comparisons, retrained without the follow-up biopsies (corrected test with "
						 f"n_train = {rt['n_train_mean']:.1f} and n_test = {rt['n_test_mean']:.1f}):")
	L += comparisons(rs["comparisons"], "The six comparisons, re-scored without the follow-up biopsies (test and correction factor of v11):")

	L += ["Out-of-fold scores of a repeat taken together, mean of the five repeats (as in the per-tissue table of v11):", "",
		  "| Model | All tissues, all samples | All tissues, retrained | All tissues, re-scored | Skin, all samples | Skin, retrained | Skin, re-scored |",
		  "|---|---|---|---|---|---|---|"]
	for m in M11.MODELS + ["tissue_only"]:
		name = M11.NAMES.get(m, "Tissue only (baseline)")
		t_ = rt["pooled"][m] if done else None
		L.append(f"| {name} | {f4(al['pooled'][m]['all_tissues'])} | {f4(t_['all_tissues']) if t_ else '–'} | "
				 f"{f4(rs['pooled'][m]['all_tissues'])} | {f4(al['pooled'][m]['skin'])} | {f4(t_['skin']) if t_ else '–'} | "
				 f"{f4(rs['pooled'][m]['skin'])} |")
	L += ["", "The tissue-only rule scores a sample by the case fraction of its tissue in the training part of its fold; "
		  "within one tissue the score differs only from fold to fold.", ""]
	return "\n".join(L) + "\n"


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--out", required=True)
	args = ap.parse_args()
	out = Path(args.out)
	if not out.is_absolute():
		out = _THIS / out
	p12, p11 = load(out), load(V11_RESULTS)
	sp = json.loads((V11_RESULTS / "splits.json").read_text())
	pool, test, ann = sp["splits"]["pool"], sp["splits"]["test"], sp["samples"]
	n_val = float(np.mean([len(p11[f"cv:r{r}:k{k}:vqc"]["quantum_vqc"]["idx"]) for r, k in CV]))
	n_train = len(pool) - n_val
	R = {"n_train_mean": n_train, "n_test_mean": n_val,
		 "tasks_done": len(p12),
		 "controls": controls(p12, p11, n_train, n_val),
		 "kernel": kernel(p12),
		 "probes": probes(p12),
		 "follow_up": follow_up(p11, p12, ann, pool, test, n_train, n_val)}
	(out / "v12_results.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
	(out / "SUMMARY.md").write_text(summary_md(R), encoding="utf-8")
	# The copy of this script next to the code that produced the task files.
	if (out / "code_snapshot").is_dir():
		shutil.copy2(Path(__file__).resolve(), out / "code_snapshot" / "summarise.py")
	print(f"{len(p12)} task files; wrote v12_results.json and SUMMARY.md in {out}")


if __name__ == "__main__":
	main()
