"""Run all tasks of v14.

  python launch.py --out results --workers 26
  python launch.py --out smoke --smoke          # one task of each kind, 4 epochs
  python launch.py --out results --only noise   # only the tasks whose name starts with "noise"

The cache, the checks and the timing of the kernel run first, one after the
other, so that the times are those of an otherwise idle machine. The rest runs
in a pool of single-threaded workers. A task whose result file exists is
skipped, so an interrupted run resumes; run_info.json keeps the record of
every launch. Each task's console output goes to logs/<task>.log.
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
CV = [(r, k) for r in range(5) for k in range(5)]
ALONE = ["prepare", "check:stages", "cost:kernel", "check:noise"]
ABLATION = ["angle", "dense_angle", "amplitude", "iqp",
			"reuploading_frozen", "projection_once", "projection_once_frozen"]       # as in v11
CONTROLS = ["no_entangler", "random_projection"]                                 # as in v12
FRACTIONS, QK_FROM = 6, 2            # learning curve of v11: six fractions, the kernel from the third upwards
EFF_N, EFF_SUBSAMPLES = [20, 10], 20


def part_path(out: Path, task: str) -> Path:
	return out / "parts" / (task.replace(":", "_") + ".json")


def main_tasks(prefix):
	return ([f"{prefix}:holdout:qk", f"{prefix}:holdout:classical"]
			+ [f"{prefix}:r{r}:k{k}:{what}" for r, k in CV for what in ("qk", "other")]
			+ [f"{prefix}:holdout:neural:s{s}" for s in range(5)]
			+ [f"{prefix}:r{r}:k{k}:vqc" for r, k in CV])


def pool_tasks():
	noise = (["noise:qk:holdout"] + [f"noise:qk:r{r}:k{k}" for r, k in CV]
			 + [f"noise:vqc:holdout:s{s}" for s in range(5)] + [f"noise:vqc:r{r}:k{k}" for r, k in CV])
	fis = list(range(FRACTIONS))[::-1]
	curve = ([f"curve:f{i}:p{p}:qk" for i in fis if i >= QK_FROM for p in range(3)]
			 + [f"curve:f{i}:p{p}:other" for i in fis for p in range(3)]
			 + [f"curve:f{i}:p{p}:vqc" for i in fis for p in range(3)])
	eff = [f"eff:n{n}:s{s}" for n in EFF_N for s in range(EFF_SUBSAMPLES)]
	ctl = [f"ctl:{c}:r{r}:k{k}" for c in CONTROLS[::-1] for r, k in CV]
	# The reference encoding on one split: v09's model must give the classifier of full:r0:k0:vqc.
	abl = ["abl:data_reuploading:r0:k0"] + [f"abl:{e}:r{r}:k{k}" for r in range(5) for e in ABLATION for k in range(5)]
	return noise + main_tasks("outer") + main_tasks("full") + ctl + main_tasks("sens") + curve + eff + abl


def smoke_tasks():
	return ["noise:qk:r0:k0", "noise:vqc:r0:k0", "outer:r0:k0:other", "outer:r0:k0:qk", "outer:r0:k0:vqc",
			"full:r0:k0:other", "full:r0:k0:qk", "full:r0:k0:vqc", "full:holdout:neural:s0", "full:holdout:classical",
			"sens:r0:k0:other", "sens:holdout:qk", "ctl:no_entangler:r0:k0", "ctl:random_projection:r0:k0",
			"curve:f0:p0:other", "curve:f0:p0:vqc", "curve:f2:p0:qk", "eff:n10:s0",
			"abl:data_reuploading:r0:k0", "abl:iqp:r0:k0", "abl:projection_once_frozen:r0:k0"]


def record_run_info(out: Path, args):
	repo = _THIS.parent.parent
	info = {"started": datetime.now().isoformat(timespec="seconds"),
			"workers": args.workers, "smoke": args.smoke, "python": sys.executable,
			"command": " ".join(sys.argv)}
	try:
		info["git_head"] = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
										  capture_output=True, text=True).stdout.strip()
		# v14 is new at the time of its run; the status shows what else differs from that commit.
		status = subprocess.run(["git", "-C", str(repo), "status", "--short", "--",
								 "GSE76809Examples"], capture_output=True, text=True).stdout
		info["git_status_of_examples"] = status.splitlines()
		freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"],
								capture_output=True, text=True).stdout
		(out / "pip_freeze.txt").write_text(freeze, encoding="utf-8")
	except Exception as exc:  # the run must not fail on bookkeeping
		info["bookkeeping_error"] = repr(exc)
	snap = out / "code_snapshot"
	snap.mkdir(exist_ok=True)
	for f in _THIS.glob("*.py"):
		shutil.copy2(f, snap / f.name)
	if (out / "run_info.json").exists():                   # an earlier launch into the same folder
		old = json.loads((out / "run_info.json").read_text())
		info["earlier_launches"] = old.pop("earlier_launches", []) + [old]
	with open(out / "run_info.json", "w") as f:
		json.dump(info, f, indent=1)


def main():
	ap = argparse.ArgumentParser()
	ap.add_argument("--out", required=True)
	ap.add_argument("--workers", type=int, default=26)
	ap.add_argument("--smoke", action="store_true")
	ap.add_argument("--only", default="", help="comma-separated prefixes of the task names to run")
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
			rc = subprocess.run([sys.executable, "-u", str(_THIS / "tasks.py"),
								 "--task", task, "--out", str(out)],
								stdout=fh, stderr=subprocess.STDOUT, env=env).returncode
		dt = time.time() - t0
		status = "DONE" if rc == 0 and part_path(out, task).exists() else f"FAIL rc={rc}"
		print(f"{datetime.now():%H:%M:%S} {status} {task} ({dt/60:.1f} min)", flush=True)
		return task, status, dt

	only = tuple(p for p in args.only.split(",") if p)
	alone = [t for t in ALONE if not only or t.startswith(only) or t == "prepare"]
	queue = [t for t in (smoke_tasks() if args.smoke else pool_tasks()) if not only or t.startswith(only)]
	failed, ran = [], []
	for task in alone:                                     # nothing else is running
		_, status, _ = run(task)
		if status.startswith("FAIL"):
			failed.append(task)
		if status != "skip":
			ran.append(task)
	if "prepare" in failed or "check:stages" in failed:
		print("the cache or the check of the stages failed: nothing else is run", flush=True)
		return 2
	with ThreadPoolExecutor(max_workers=args.workers) as pool:
		for task, status, _ in pool.map(run, queue):
			if status.startswith("FAIL"):
				failed.append(task)
			if status != "skip":
				ran.append(task)
	info = json.loads((out / "run_info.json").read_text())
	info.update({"finished": datetime.now().isoformat(timespec="seconds"),
				 "tasks": len(alone) + len(queue), "tasks_run": ran if len(ran) < 10 else len(ran),
				 "failed": failed})
	(out / "run_info.json").write_text(json.dumps(info, indent=1))
	print(f"{datetime.now():%H:%M:%S} ALL FINISHED: {len(alone) + len(queue)} tasks, {len(ran)} run, "
		  f"{len(failed)} failed {failed}", flush=True)
	return 0 if not failed else 2


if __name__ == "__main__":
	sys.exit(main())
