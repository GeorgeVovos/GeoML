"""Run all tasks of the v11 protocol with a pool of single-threaded workers.

  python launch.py --out results --workers 14
  python launch.py --out smoke --smoke          # one task of each kind, 4 epochs

Tasks run in tiers, most important first; inside a tier the slowest go
first. A task whose result file exists is skipped, so an interrupted run
resumes where it stopped. Each task's console output goes to logs/<task>.log;
this script prints one line per task start, end or failure.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS))
from run_task import (EFF_N_PER_CLASS, EFF_SUBSAMPLES, FRACTIONS,  # noqa: E402
					  N_HOLDOUT_SEEDS, QK_MIN_FRACTION, part_path)

ABLATION_ENCODINGS = ["angle", "dense_angle", "amplitude", "iqp",
					  "reuploading_frozen", "projection_once", "projection_once_frozen"]


def all_tasks(ablation_repeats: int = 5):
	tiers = []
	cv = [(r, k) for r in range(5) for k in range(5)]
	tiers.append(
		["holdout:qk"] + [f"cv:r{r}:k{k}:qk" for r, k in cv]
		+ [f"holdout:neural:s{s}" for s in range(N_HOLDOUT_SEEDS)]
		+ [f"cv:r{r}:k{k}:vqc" for r, k in cv]
		+ [f"cv:r{r}:k{k}:other" for r, k in cv] + ["holdout:classical"])
	fis = list(range(len(FRACTIONS)))[::-1]
	tiers.append(
		[f"curve:f{i}:p{p}:qk" for i in fis if FRACTIONS[i] >= QK_MIN_FRACTION for p in range(3)]
		+ [f"curve:f{i}:p{p}:vqc" for i in fis for p in range(3)]
		+ [f"curve:f{i}:p{p}:other" for i in fis for p in range(3)])
	tiers.append([f"eff:n{n}:s{s}" for n in sorted(EFF_N_PER_CLASS, reverse=True)
				  for s in range(EFF_SUBSAMPLES)])
	for r in range(ablation_repeats):
		tier = [f"abl:{e}:r{r}:k{k}" for e in ABLATION_ENCODINGS for k in range(5)]
		if r == 0:
			# Consistency check: v09's model with the reference encoding must
			# reproduce the VQC of cv:r0:k0 exactly (same seed, same split).
			tier.append("abl:data_reuploading:r0:k0")
		tiers.append(tier)
	return tiers


def smoke_tasks():
	return [["holdout:qk", "holdout:neural:s0", "holdout:classical",
			 "cv:r0:k0:vqc", "cv:r0:k0:other", "cv:r0:k0:qk",
			 "curve:f0:p0:vqc", "curve:f0:p0:other", "curve:f2:p0:qk",
			 "eff:n10:s0", "abl:projection_once_frozen:r0:k0", "abl:iqp:r0:k0",
			 "abl:data_reuploading:r0:k0"]]


def record_run_info(out: Path, args):
	repo = _THIS.parent.parent
	info = {"started": datetime.now().isoformat(timespec="seconds"),
			"workers": args.workers, "smoke": args.smoke, "python": sys.executable,
			"command": " ".join(sys.argv)}
	try:
		info["git_head"] = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
										  capture_output=True, text=True).stdout.strip()
		diff = subprocess.run(["git", "-C", str(repo), "diff", "HEAD", "--",
							   "GSE76809Examples"], capture_output=True, text=True).stdout
		(out / "code_changes.patch").write_text(diff, encoding="utf-8")
		freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"],
								capture_output=True, text=True).stdout
		(out / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
	except Exception as exc:  # the run must not fail on bookkeeping
		info["bookkeeping_error"] = repr(exc)
	snap = out / "code_snapshot"
	snap.mkdir(exist_ok=True)
	for f in _THIS.glob("*.py"):
		shutil.copy2(f, snap / f.name)
	with open(out / "run_info.json", "w") as f:
		json.dump(info, f, indent=1)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--out", required=True)
	ap.add_argument("--workers", type=int, default=14)
	ap.add_argument("--smoke", action="store_true")
	ap.add_argument("--ablation-repeats", type=int, default=5)
	args = ap.parse_args()

	out = Path(args.out)
	if not out.is_absolute():
		out = _THIS / out
	(out / "logs").mkdir(parents=True, exist_ok=True)
	record_run_info(out, args)

	env = dict(os.environ)
	env.update({"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
				"OPENBLAS_NUM_THREADS": "1", "LOKY_MAX_CPU_COUNT": "1",
				"PYTHONIOENCODING": "utf-8"})
	if args.smoke:
		env["V11_SMOKE"] = "1"

	def run(task):
		if part_path(out, task).exists():
			return task, "skip", 0.0
		log = out / "logs" / (task.replace(":", "_") + ".log")
		t0 = time.time()
		print(f"{datetime.now():%H:%M:%S} START {task}", flush=True)
		with open(log, "w", encoding="utf-8") as fh:
			rc = subprocess.run([sys.executable, "-u", str(_THIS / "run_task.py"),
								 "--task", task, "--out", str(out)],
								stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
		dt = time.time() - t0
		status = "DONE" if rc == 0 and part_path(out, task).exists() else f"FAIL rc={rc}"
		print(f"{datetime.now():%H:%M:%S} {status} {task} ({dt/60:.1f} min)", flush=True)
		return task, status, dt

	# The data cache and splits.json are written once, before the workers start.
	t = run("prepare")
	if not t[1].startswith(("DONE", "skip")):
		print("prepare failed; see logs/prepare.log", flush=True)
		return 1

	tiers = smoke_tasks() if args.smoke else all_tasks(args.ablation_repeats)
	queue = [t for tier in tiers for t in tier]
	failed = []
	with ThreadPoolExecutor(max_workers=args.workers) as pool:
		for task, status, _ in pool.map(run, queue):
			if status.startswith("FAIL"):
				failed.append(task)
	print(f"{datetime.now():%H:%M:%S} ALL FINISHED: {len(queue)} tasks, "
		  f"{len(failed)} failed {failed}", flush=True)
	return 0 if not failed else 2


if __name__ == "__main__":
	sys.exit(main())
