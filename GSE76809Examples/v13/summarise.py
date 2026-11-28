"""Statistics of v13 and its summary.

  python summarise.py --out results

Reads results/parts (v13) and ../v11/results (the reported run, which v13
does not change). Writes results/v13_results.json and results/SUMMARY.md.

1. Nested preprocessing. The six models with stages 8 to 11 fitted inside the
   inner splits, against the reported run on the same 25 splits and the same
   held-out split; the six comparisons with the corrected repeated-CV t-test
   of v11's merge.py and Holm over six.
2. Held-out intervals. The bootstrap of v11 resamples samples; here patients
   are resampled as well, from the stored scores of the reported run.
3. Cost. The quantum kernel from state vectors and the classifier with one
   circuit execution per batch, against the implementations of the reported
   run.
4. Readout. The operator that each of the 12 single-qubit observables
   measures on the state before the last entangling ring.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.metrics import roc_auc_score

_THIS = Path(__file__).resolve().parent
_ROOT = _THIS.parent
sys.path.insert(0, str(_ROOT))
sys.path.insert(0, str(_ROOT / "v11"))
import merge as M11  # noqa: E402  (corrected_test, bootstrap, model names, the family of six)
from shared.stats_utils import holm_bonferroni  # noqa: E402

V11_RESULTS = _ROOT / "v11" / "results"
CV = [(r, k) for r in range(5) for k in range(5)]
TUNED = ["classical_xgb", "classical_svm", "classical_logreg", "quantum_kernel"]
NEURAL = ["quantum_vqc", "classical_mlp"]
PART = {"quantum_vqc": "vqc", "quantum_kernel": "qk", "classical_mlp": "other",
		"classical_svm": "other", "classical_xgb": "other", "classical_logreg": "other"}
HOLDOUT_PART = {"quantum_kernel": "qk", "classical_svm": "classical", "classical_xgb": "classical",
				"classical_logreg": "classical"}
LONG = {"quantum_vqc": "Variational quantum classifier", "quantum_kernel": "Quantum kernel",
		"classical_mlp": "Neural network (twin of the classifier)", "classical_svm": "RBF support-vector machine",
		"classical_xgb": "XGBoost", "classical_logreg": "Logistic regression"}


def load(out: Path):
	parts = {}
	for f in sorted((out / "parts").glob("*.json")):
		rec = json.loads(f.read_text())
		parts[rec["task"]] = rec["result"]
	return parts


def spread(values):
	v = np.asarray(values, float)
	return {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}


def six_comparisons(A, n_train, n_val):
	rows = [M11.corrected_test(A[a] - A[b], n_train, n_val) for a, b in M11.FAMILY6]
	out = {}
	for (a, b), row, h in zip(M11.FAMILY6, rows, holm_bonferroni([r["p"] for r in rows])):
		row["holm6"] = float(h)
		# "p" is the corrected test before Holm. The ordinary paired t-test counts the 25 overlapping splits as
		# independent; the thesis calls it the uncorrected test.
		row["p_uncorrected"] = float(2 * stats.t.sf(abs(row["mean_diff"]) * np.sqrt(row["n"]) / row["sd_diff"], row["df"]))
		out[f"{a} - {b}"] = row
	return out


# --------------------------------------------------------------------------- #

def nested(p13, p11, n_train, n_val):
	need = [f"nest:r{r}:k{k}:{w}" for r, k in CV for w in ("vqc", "other", "qk")]
	out = {"cv_tasks": len(need), "cv_tasks_done": sum(t in p13 for t in need)}
	if out["cv_tasks_done"] < len(need):
		return out
	v11 = {m: [p11[f"cv:r{r}:k{k}:{PART[m]}"][m] for r, k in CV] for m in M11.MODELS}
	v13 = {m: [p13[f"nest:r{r}:k{k}:{PART[m]}"][m] for r, k in CV] for m in M11.MODELS}
	for m in M11.MODELS:
		assert all(a["idx"] == b["idx"] for a, b in zip(v11[m], v13[m])), "splits differ from the reported run"
	A11 = {m: np.array([x["auc"] for x in v11[m]]) for m in M11.MODELS}
	A13 = {m: np.array([x["auc"] for x in v13[m]]) for m in M11.MODELS}

	out["checks"] = {
		"search_of_v11_reproduced_in": {m: int(sum(bool(x.get("plain_reproduces_v11")) for x in v13[m])) for m in TUNED},
		"twin_of_v11_reproduced_in": int(sum(bool(x.get("plain_reproduces_v11")) for x in v13["classical_mlp"])),
		"same_setting_gives_same_auc": bool(all(a["auc"] == b["auc"] or abs(a["auc"] - b["auc"]) < 1e-9
												for m in TUNED for a, b in zip(v11[m], v13[m]) if b["same_setting"]))}
	out["models"] = {}
	for m in M11.MODELS:
		diff = A13[m] - A11[m]
		row = {"reported": {"mean_auc": float(A11[m].mean()), "sd_auc": float(A11[m].std(ddof=1))},
			   "nested": {"mean_auc": float(A13[m].mean()), "sd_auc": float(A13[m].std(ddof=1)),
						  "min_auc": float(A13[m].min()), "max_auc": float(A13[m].max())},
			   "change": {"mean": float(diff.mean()), "min": float(diff.min()), "max": float(diff.max()),
						  "splits_changed": int((diff != 0).sum()), "splits_higher": int((diff > 0).sum()),
						  "splits_lower": int((diff < 0).sum())},
			   "aucs": {f"r{r}k{k}": float(a) for (r, k), a in zip(CV, A13[m])}}
		if (diff != 0).any():
			t = M11.corrected_test(diff, n_train, n_val)
			row["change"].update({"ci95": t["ci95"], "p": t["p"]})
		if m in TUNED:
			same = [bool(x["same_setting"]) for x in v13[m]]
			plain = np.array([x["plain_inner_auc"] for x in v13[m]])
			inner = np.array([x["inner_auc"] for x in v13[m]])
			row["tuning"] = {
				"splits_with_the_setting_of_the_reported_run": int(sum(same)),
				"inner_auc_reported_search": spread(plain), "inner_auc_nested_search": spread(inner),
				"inner_auc_difference": spread(plain - inner),
				"splits_where_reported_inner_auc_is_higher": int((plain > inner).sum()),
				"outer_auc_reported": float(A11[m].mean()),
				"settings_nested": dict(Counter(json.dumps(x["best_params"], sort_keys=True) for x in v13[m])),
				"settings_reported": dict(Counter(json.dumps(x["best_params"], sort_keys=True) for x in v11[m]))}
		else:
			a = np.array([x["best_val_auc"] for x in v11[m]])
			b = np.array([x["best_val_auc"] for x in v13[m]])
			row["early_stopping"] = {
				"stopping_auc_reported": spread(a), "stopping_auc_nested": spread(b),
				"stopping_auc_difference": spread(a - b),
				"splits_where_reported_stopping_auc_is_higher": int((a > b).sum()),
				"best_epoch_reported": float(np.mean([x["best_epoch"] for x in v11[m]])),
				"best_epoch_nested": float(np.mean([x["best_epoch"] for x in v13[m]]))}
		out["models"][m] = row

	shared = [p13[f"nest:r{r}:k{k}:other"]["classical_mlp"]["shared_probes"] for r, k in CV]
	out["probes_shared_by_whole_and_fitting_part"] = dict(spread(shared), of=16,
														  histogram={str(k): v for k, v in sorted(Counter(shared).items())})
	out["comparisons_reported"] = six_comparisons(A11, n_train, n_val)
	out["comparisons_nested"] = six_comparisons(A13, n_train, n_val)
	out["detected_at_0.05_after_holm"] = {
		"reported": [k for k, v in out["comparisons_reported"].items() if v["holm6"] < 0.05],
		"nested": [k for k, v in out["comparisons_nested"].items() if v["holm6"] < 0.05]}
	out["smallest_p"] = {"reported": float(min(v["p"] for v in out["comparisons_reported"].values())),
						 "nested": float(min(v["p"] for v in out["comparisons_nested"].values()))}
	# "smallest_p" is of the corrected test, before Holm. The uncorrected test is listed apart.
	out["uncorrected_test"] = {
		k: {"smallest_p": float(min(v["p_uncorrected"] for v in out[c].values())),
			"below_0.05": int(sum(v["p_uncorrected"] < 0.05 for v in out[c].values()))}
		for k, c in (("reported", "comparisons_reported"), ("nested", "comparisons_nested"))}

	# ---- held-out set -------------------------------------------------------
	ho = {}
	tasks = [f"nest:holdout:neural:s{s}" for s in range(5)] + ["nest:holdout:classical", "nest:holdout:qk"]
	if all(t in p13 for t in tasks):
		for m in NEURAL:
			a = [p11[f"holdout:neural:s{s}"][m]["auc"] for s in range(5)]
			b = [p13[f"nest:holdout:neural:s{s}"][m]["auc"] for s in range(5)]
			ho[m] = {"reported": float(np.mean(a)), "nested": float(np.mean(b)), "reported_by_seed": a, "nested_by_seed": b,
					 "nested_sd_over_seeds": float(np.std(b, ddof=1)), "reported_sd_over_seeds": float(np.std(a, ddof=1))}
		for m in TUNED:
			a, b = p11[f"holdout:{HOLDOUT_PART[m]}"][m], p13[f"nest:holdout:{HOLDOUT_PART[m]}"][m]
			assert a["idx"] == b["idx"]
			ho[m] = {"reported": a["auc"], "nested": b["auc"], "same_setting": bool(b["same_setting"]),
					 "setting_reported": a["best_params"], "setting_nested": b["best_params"],
					 "inner_auc_reported_search": b["plain_inner_auc"], "inner_auc_nested_search": b["inner_auc"]}
		out["checks"]["final_run_search_of_v11_reproduced"] = {
			m: bool(p13[f"nest:holdout:{HOLDOUT_PART[m]}"][m].get("plain_reproduces_v11")) for m in TUNED}
		out["checks"]["final_run_twin_of_v11_reproduced_in_seeds"] = int(sum(
			bool(p13[f"nest:holdout:neural:s{s}"]["classical_mlp"].get("plain_reproduces_v11")) for s in range(5)))
	out["holdout"] = ho
	return out


# --------------------------------------------------------------------------- #

def patient_bootstrap_auc(y, s, patient, n_boot=2000, seed=2026):
	"""As v11's bootstrap_auc, but a draw takes a patient with all of that
	patient's samples. Patients are drawn within their class, as samples are
	in v11."""
	y, s, patient = np.asarray(y), np.asarray(s, float), np.asarray(patient)
	rng = np.random.RandomState(seed)
	members = {p: np.where(patient == p)[0] for p in np.unique(patient)}
	assert all(len(set(y[i].tolist())) == 1 for i in members.values()), "a patient with both labels"
	pos = sorted(p for p, i in members.items() if y[i[0]] == 1)
	neg = sorted(p for p, i in members.items() if y[i[0]] == 0)
	vals = []
	for _ in range(n_boot):
		drawn = list(rng.choice(pos, len(pos))) + list(rng.choice(neg, len(neg)))
		idx = np.concatenate([members[p] for p in drawn])
		vals.append(roc_auc_score(y[idx], s[idx]))
	return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))], len(pos), len(neg)


def holdout_intervals(p11, ann):
	y_all, patient = np.asarray(ann["y"]), np.asarray(ann["patient"])
	out = {"models": {}}
	for m in M11.MODELS:
		res = p11["holdout:neural:s0"][m] if m in NEURAL else p11[f"holdout:{HOLDOUT_PART[m]}"][m]
		idx, sc = np.asarray(res["idx"]), np.asarray(res["scores"], float)
		y = y_all[idx]
		by_patient, n_pos, n_neg = patient_bootstrap_auc(y, sc, patient[idx])
		pos, neg = sc[y == 1], sc[y == 0]
		ties = int((pos[:, None] == neg[None, :]).sum())
		pairs = len(pos) * len(neg)
		out["models"][m] = {
			"auc": res["auc"], "seed_0_of_five": m in NEURAL,
			"ci95_by_sample": M11.bootstrap_auc(y, sc), "ci95_by_patient": by_patient,
			"pairs": pairs, "auc_times_pairs": float(res["auc"] * pairs), "tied_pairs": ties,
			"distinct_scores": int(len(np.unique(sc))),
			"scores_equal_to_one": {"cases": int((pos == 1.0).sum()), "controls": int((neg == 1.0).sum())}}
		for key in ("ci95_by_sample", "ci95_by_patient"):
			lo, hi = out["models"][m][key]
			out["models"][m]["width_" + key[5:]] = hi - lo
	out.update({"samples": int(len(idx)), "cases": int((y == 1).sum()), "controls": int((y == 0).sum()),
				"patients": n_pos + n_neg, "case_patients": n_pos, "control_patients": n_neg,
				"auc_step_without_ties": 1.0 / pairs, "auc_step_with_ties": 0.5 / pairs,
				"resamples": 2000, "seed": 2026})
	return out


def cost(p13):
	out = {}
	k = p13.get("cost:kernel")
	if k:
		rep = k["reported_run"]
		out["kernel"] = dict(k)
		# "state_vectors" in the task result counts the samples. kernel_from_states prepares the states of both of
		# its arguments, so the training states are prepared a second time for the test matrix.
		out["kernel"]["state_preparations"] = 2 * k["n_train"] + k["n_test"]
		out["kernel"]["ratios"] = {
			"reported_time / state_vector_arm": rep["time_s"] / k["state_vector_seconds_arm"],
			"circuit_projected / state_vector_matrices": k["circuit_seconds_projected"] / k["state_vector_seconds_matrices"],
			"reported_time / circuit_projected (load of the parallel run)": rep["time_s"] / k["circuit_seconds_projected"],
			"state_vector_arm / classical_twin": k["state_vector_seconds_arm"] / k["classical_twin_seconds"],
			"reported: kernel / classical_twin": rep["time_s"] / rep["classical_twin_time_s"] if rep.get("classical_twin_time_s") else None}
	v = p13.get("cost:vqc")
	if v:
		rep = v["reported_run"]
		out["vqc"] = dict(v)
		out["vqc"]["ratios"] = {
			"per_sample / batched": v["seconds_per_epoch_per_sample"] / v["seconds_per_epoch_batched"],
			"per_sample / classical_twin": v["seconds_per_epoch_per_sample"] / v["seconds_per_epoch_classical_twin"],
			"batched / classical_twin": v["seconds_per_epoch_batched"] / v["seconds_per_epoch_classical_twin"],
			"reported: vqc / classical_twin": rep["vqc_time_s"] / rep["twin_time_s"] if rep.get("vqc_time_s") else None}
		out["vqc"]["seconds_per_row_per_sample"] = v["seconds_per_epoch_per_sample"] / v["rows"]
		out["vqc"]["seconds_per_row_batched"] = v["seconds_per_epoch_batched"] / v["rows"]
	return out


# --------------------------------------------------------------------------- #

def f4(x):
	return f"{x:.4f}"


def summary_md(R):
	L = ["# v13 — answers to the review of November 2026: results", "",
		 "Every number is in `v13_results.json`. The reported run (v11) is unchanged. v13 was designed after the "
		 "results of v11 and v12 were known; it is an additional analysis and replaces no reported number.", ""]
	n = R["nested"]
	L += ["## 1. Stages 8 to 11 inside the inner splits", ""]
	if "models" not in n:
		L += [f"{n['cv_tasks_done']} of {n['cv_tasks']} cross-validation tasks done.", ""]
	else:
		c = n["checks"]
		L += [f"Twenty-five splits of v11; corrected repeated-CV t-test with n_train = {R['n_train_mean']:.1f} and "
			  f"n_test = {R['n_test_mean']:.1f}; Holm over six.", "",
			  "Checks: the search of v11, run through the code of v13, returns the settings and the scores of the "
			  "reported run in " + ", ".join(f"{v} of 25 splits ({M11.NAMES[m]})" for m, v in c["search_of_v11_reproduced_in"].items())
			  + f"; the twin network of v11 through the neural path of v13 returns the stored scores in "
			  f"{c['twin_of_v11_reproduced_in']} of 25; where the nested search chooses the setting of the reported run the "
			  f"AUC is that of the reported run: {c['same_setting_gives_same_auc']}.", "",
			  "| Model | CV AUC, reported (v11) | CV AUC, nested | Mean change (range) | 95% CI of the change | Splits higher / lower / equal |",
			  "|---|---|---|---|---|---|"]
		for m in M11.MODELS:
			r = n["models"][m]
			ch = r["change"]
			ci = f"{ch['ci95'][0]:+.3f} to {ch['ci95'][1]:+.3f}" if "ci95" in ch else "–"
			L.append(f"| {LONG[m]} | {f4(r['reported']['mean_auc'])} ± {f4(r['reported']['sd_auc'])} | "
					 f"{f4(r['nested']['mean_auc'])} ± {f4(r['nested']['sd_auc'])} | {ch['mean']:+.4f} ({ch['min']:+.3f} to {ch['max']:+.3f}) | "
					 f"{ci} | {ch['splits_higher']} / {ch['splits_lower']} / {25 - ch['splits_changed']} |")
		L += ["", "CV AUC: mean ± SD of the 25 per-split values.", "",
			  "The six comparisons:", "",
			  "| Pair | Mean diff., reported | Corrected p | Holm (6) | Mean diff., nested | 95% CI | Corrected p | Holm (6) | "
			  "Critical diff. | MDE 80% |",
			  "|---|---|---|---|---|---|---|---|---|---|"]
		for pair, row in n["comparisons_nested"].items():
			a, b = pair.split(" - ")
			old = n["comparisons_reported"][pair]
			L.append(f"| {M11.NAMES[a]} − {M11.NAMES[b]} | {old['mean_diff']:+.4f} | {f4(old['p'])} | {f4(old['holm6'])} | "
					 f"{row['mean_diff']:+.4f} | {row['ci95'][0]:+.3f} to {row['ci95'][1]:+.3f} | {f4(row['p'])} | {f4(row['holm6'])} | "
					 f"{row['mde50']:.3f} | {row['mde80']:.3f} |")
		d, u = n["detected_at_0.05_after_holm"], n["uncorrected_test"]
		L += ["", f"Comparisons below 0.05 after Holm: reported {len(d['reported'])}, nested {len(d['nested'])}. Smallest "
			  f"p of the corrected test, before Holm: reported {f4(n['smallest_p']['reported'])}, nested "
			  f"{f4(n['smallest_p']['nested'])}. The uncorrected paired t-test, which counts the 25 overlapping splits as "
			  f"independent, puts {u['reported']['below_0.05']} of the six below 0.05 in the reported run (smallest p "
			  f"{f4(u['reported']['smallest_p'])}) and {u['nested']['below_0.05']} in the nested run (smallest p "
			  f"{f4(u['nested']['smallest_p'])}).", "",
			  "What the inner validation saw. Inner AUC of the chosen setting, mean over the 25 splits (range):", "",
			  "| Model | Inner AUC, search of v11 | Inner AUC, nested search | Difference | Splits where v11's is higher | "
			  "Outer AUC (v11) | Splits with the same setting |", "|---|---|---|---|---|---|---|"]
		for m in TUNED:
			t = n["models"][m]["tuning"]
			a, b, dd = t["inner_auc_reported_search"], t["inner_auc_nested_search"], t["inner_auc_difference"]
			L.append(f"| {LONG[m]} | {f4(a['mean'])} ({a['min']:.3f} to {a['max']:.3f}) | {f4(b['mean'])} ({b['min']:.3f} to {b['max']:.3f}) | "
					 f"{dd['mean']:+.4f} | {t['splits_where_reported_inner_auc_is_higher']} of 25 | {f4(t['outer_auc_reported'])} | "
					 f"{t['splits_with_the_setting_of_the_reported_run']} of 25 |")
		L += ["", "AUC on the early-stopping part at the chosen epoch, mean over the 25 splits (range):", "",
			  "| Model | Reported (v11) | Nested | Difference | Splits where v11's is higher | Mean chosen epoch, v11 / nested |",
			  "|---|---|---|---|---|---|"]
		for m in NEURAL:
			e = n["models"][m]["early_stopping"]
			a, b, dd = e["stopping_auc_reported"], e["stopping_auc_nested"], e["stopping_auc_difference"]
			L.append(f"| {LONG[m]} | {f4(a['mean'])} ({a['min']:.3f} to {a['max']:.3f}) | {f4(b['mean'])} ({b['min']:.3f} to {b['max']:.3f}) | "
					 f"{dd['mean']:+.4f} | {e['splits_where_reported_stopping_auc_is_higher']} of 25 | "
					 f"{e['best_epoch_reported']:.1f} / {e['best_epoch_nested']:.1f} |")
		s = n["probes_shared_by_whole_and_fitting_part"]
		L += ["", f"Of the 16 probes chosen on the whole training part of a split, {s['mean']:.1f} on average "
			  f"({s['min']:.0f} to {s['max']:.0f}) are also chosen on the fitting part of its inner split alone.", ""]
		if n["holdout"]:
			L += ["Held-out set (56 samples; the two neural models are the mean of five seeds):", "",
				  "| Model | AUC, reported (v11) | AUC, nested | Setting, reported | Setting, nested |", "|---|---|---|---|---|"]
			for m in M11.MODELS:
				h = n["holdout"][m]
				if m in NEURAL:
					L.append(f"| {LONG[m]} | {f4(h['reported'])} ± {f4(h['reported_sd_over_seeds'])} | "
							 f"{f4(h['nested'])} ± {f4(h['nested_sd_over_seeds'])} | – | – |")
				else:
					L.append(f"| {LONG[m]} | {f4(h['reported'])} | {f4(h['nested'])} | {h['setting_reported']} | {h['setting_nested']} |")
			L.append("")

	h = R["holdout_intervals"]
	L += ["## 2. Intervals of the held-out AUC, by sample and by patient", "",
		  f"Held-out set: {h['samples']} samples ({h['cases']} cases, {h['controls']} controls) of {h['patients']} patients "
		  f"({h['case_patients']} with cases, {h['control_patients']} controls). Percentile bootstrap, {h['resamples']} resamples, "
		  f"seed {h['seed']}, within class; scores of the reported run (first of the five seeds for the two neural models).", "",
		  "| Model | AUC | 95% interval, samples resampled (v11) | Width | 95% interval, patients resampled | Width | AUC × 495 | Tied pairs |",
		  "|---|---|---|---|---|---|---|---|"]
	for m in M11.MODELS:
		x = h["models"][m]
		a, b = x["ci95_by_sample"], x["ci95_by_patient"]
		L.append(f"| {LONG[m]} | {f4(x['auc'])} | {f4(a[0])} to {f4(a[1])} | {x['width_by_sample']:.3f} | "
				 f"{f4(b[0])} to {f4(b[1])} | {x['width_by_patient']:.3f} | {x['auc_times_pairs']:.1f} | {x['tied_pairs']} |")
	L += ["", f"The AUC is a count of case–control pairs out of {h['cases']} × {h['controls']} = {h['cases'] * h['controls']}; "
		  f"a tied pair counts one half, so the AUC moves in steps of {h['auc_step_with_ties']:.4f} where scores tie and "
		  f"{h['auc_step_without_ties']:.4f} otherwise.", ""]

	c = R["cost"]
	L += ["## 3. Cost of the two quantum models with another implementation", ""]
	if "kernel" in c:
		k = c["kernel"]
		rep, ra = k["reported_run"], k["ratios"]
		L += [f"Quantum kernel, final training run ({k['n_train']} training and {k['n_test']} held-out samples, "
			  f"{k['entries']} kernel entries), one thread, nothing else running:", "",
			  "| Quantity | Value |", "|---|---|",
			  f"| Reported run: one circuit per entry, during the parallel run | {rep['time_s']:.0f} s ({1000 * rep['seconds_per_entry']:.1f} ms per entry) |",
			  f"| The same circuit on the idle machine, {k['circuit_entries_timed']} entries timed | {1000 * k['circuit_seconds_per_entry']:.1f} ms per entry, {k['circuit_seconds_projected']:.0f} s for all entries |",
			  f"| State vectors and their overlaps, the two matrices: {k['state_preparations']} state preparations for the "
			  f"{k['state_vectors']} samples | {k['state_vector_seconds_matrices']:.2f} s |",
			  f"| The whole arm on state vectors (matrices, tuning of C, fit, scores) | {k['state_vector_seconds_arm']:.2f} s |",
			  f"| Classical twin (RBF support-vector machine, tuned) | {k['classical_twin_seconds']:.2f} s |",
			  f"| Largest difference of an entry from the circuit's | {k['max_entry_difference']:.1e} |",
			  f"| Largest difference of a held-out score from the reported run's | {k.get('max_score_difference', float('nan')):.1e} |",
			  f"| AUC and C, state vectors / reported run | {f4(k['auc'])}, {k['best_params']['C']} / {f4(rep['auc'])}, {rep['best_params']['C']} |",
			  "", f"Reported time over the whole arm on state vectors: {ra['reported_time / state_vector_arm']:.0f}. "
			  f"Whole arm on state vectors over the classical twin: {ra['state_vector_arm / classical_twin']:.1f}. "
			  f"The training states are prepared twice, once for each matrix ({k['n_train']} + {k['n_test']} + "
			  f"{k['n_train']} preparations); keeping them would need {k['state_vectors']} and was not timed.", ""]
	if "vqc" in c:
		v = c["vqc"]
		rep, ra = v["reported_run"], v["ratios"]
		L += [f"Variational classifier, one epoch on the {v['rows']} rows of the final training run after oversampling, "
			  f"batches of {v['batch_size']}, one thread, nothing else running ({v['epochs_timed']} epochs timed):", "",
			  "| Quantity | Value |", "|---|---|",
			  f"| One circuit execution per sample (the reported implementation) | {v['seconds_per_epoch_per_sample']:.2f} s per epoch ({1000 * v['seconds_per_row_per_sample']:.1f} ms per row) |",
			  f"| One circuit execution per batch | {v['seconds_per_epoch_batched']:.2f} s per epoch ({1000 * v['seconds_per_row_batched']:.2f} ms per row) |",
			  f"| Classical twin | {1000 * v['seconds_per_epoch_classical_twin']:.1f} ms per epoch |",
			  f"| Largest difference of an output between the two circuits, before / after the epochs | {v['max_output_difference_before']:.1e} / {v['max_output_difference_after']:.1e} |",
			  f"| Largest difference of a parameter after the epochs | {v['max_parameter_difference_after']:.1e} |",
			  "", f"Per sample over per batch: {ra['per_sample / batched']:.1f}. Per batch over the classical twin: "
			  f"{ra['batched / classical_twin']:.0f}. Per sample over the classical twin: {ra['per_sample / classical_twin']:.0f}."
			  + (f" Reported run, whole training: {rep['vqc_time_s']:.0f} s against {rep['twin_time_s']:.2f} s, ratio "
				 f"{ra['reported: vqc / classical_twin']:.0f}." if rep.get("vqc_time_s") else ""), ""]

	r = R["readout"]
	L += ["## 4. What the readout measures", ""]
	if r:
		L += ["The classifier measures Z, X and Y on each of the four qubits after the last entangling ring. On the state "
			  "before that ring, each of these 12 measurements is the expectation of one Pauli string "
			  "(leftmost letter: qubit 0):", "",
			  "| Measured after the ring | String before the ring | Sign | Qubits it acts on |", "|---|---|---|---|"]
		for name, o in r["observables"].items():
			L.append(f"| {name[0]} on qubit {name[1]} | {o['string']} | {'+' if o['sign'] > 0 else '−'} | {o['qubits']} |")
		by = Counter(o["qubits"] for o in r["observables"].values())
		L += ["", "Strings on " + ", ".join(f"{k} qubits: {by[k]}" for k in sorted(by)) + f". Checked on the circuit of v06 with "
			  f"{r['states_checked']} random inputs and weights: largest difference {r['max_difference_on_circuit']:.1e}.", ""]
	if R.get("stage_check"):
		s = R["stage_check"]
		L += ["## 5. Check of the stages", "",
			  f"Stages 8 to 11 as written in v13 (`nested.FoldStages`), fitted on the training part of each of the "
			  f"{s['splits']} splits, against the features of v11: largest difference {s['max_difference']:.1e}.", ""]
	return "\n".join(L) + "\n"


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--out", required=True)
	args = ap.parse_args()
	out = Path(args.out)
	if not out.is_absolute():
		out = _THIS / out
	p13, p11 = load(out), load(V11_RESULTS)
	sp = json.loads((V11_RESULTS / "splits.json").read_text())
	pool, ann = sp["splits"]["pool"], sp["samples"]
	n_val = float(np.mean([len(p11[f"cv:r{r}:k{k}:vqc"]["quantum_vqc"]["idx"]) for r, k in CV]))
	n_train = len(pool) - n_val
	R = {"n_train_mean": n_train, "n_test_mean": n_val, "tasks_done": len(p13),
		 "nested": nested(p13, p11, n_train, n_val),
		 "holdout_intervals": holdout_intervals(p11, ann),
		 "cost": cost(p13),
		 "readout": p13.get("readout", {}),
		 "stage_check": p13.get("check:stages", {})}
	(out / "v13_results.json").write_text(json.dumps(R, indent=1), encoding="utf-8")
	(out / "SUMMARY.md").write_text(summary_md(R), encoding="utf-8")
	if (out / "code_snapshot").is_dir():
		shutil.copy2(Path(__file__).resolve(), out / "code_snapshot" / "summarise.py")
	print(f"{len(p13)} task files; wrote v13_results.json and SUMMARY.md in {out}")


if __name__ == "__main__":
	main()
