"""Run all tasks of v13.

  python launch.py --out results --workers 26
  python launch.py --out smoke --smoke          # one task of each kind, 4 epochs

The check of the stages and the three measurements (readout, cost:kernel,
cost:vqc) run first, one after the other, so that the times are those of an
otherwise idle machine. The rest runs in a pool of single-threaded workers,
fast tasks first. A task whose result file exists is skipped, so an
interrupted run resumes, and a task whose result file has been removed is run
again; run_info.json keeps the record of every launch. Each task's console
output goes to logs/<task>.log.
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
ALONE = ["check:stages", "readout", "cost:kernel", "cost:vqc"]


def part_path(out: Path, task: str) -> Path:
	return out / "parts" / (task.replace(":", "_") + ".json")


def pool_tasks():
	fast = (["nest:holdout:classical", "nest:holdout:qk"]
			+ [f"nest:r{r}:k{k}:{what}" for r, k in CV for what in ("other", "qk")])
	slow = ([f"nest:holdout:neural:s{s}" for s in range(5)]
			+ [f"nest:r{r}:k{k}:vqc" for r, k in CV])
	return fast + slow


def smoke_tasks():
	return ["nest:r0:k0:other", "nest:r0:k0:qk", "nest:r0:k0:vqc",
			"nest:holdout:classical", "nest:holdout:neural:s0"]


def record_run_info(out: Path, args):
	repo = _THIS.parent.parent
	info = {"started": datetime.now().isoformat(timespec="seconds"),
			"workers": args.workers, "smoke": args.smoke, "python": sys.executable,
			"command": " ".join(sys.argv)}
	try:
		info["git_head"] = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
										  capture_output=True, text=True).stdout.strip()
		# v13 is new at the time of its run; the status shows that v06 to v12 are untouched.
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

	failed, ran = [], []
	for task in ALONE:                                     # nothing else is running
		_, status, _ = run(task)
		if status.startswith("FAIL"):
			failed.append(task)
		if status != "skip":
			ran.append(task)
	queue = smoke_tasks() if args.smoke else pool_tasks()
	with ThreadPoolExecutor(max_workers=args.workers) as pool:
		for task, status, _ in pool.map(run, queue):
			if status.startswith("FAIL"):
				failed.append(task)
			if status != "skip":
				ran.append(task)
	info = json.loads((out / "run_info.json").read_text())
	info.update({"finished": datetime.now().isoformat(timespec="seconds"),
				 "tasks": len(ALONE) + len(queue), "tasks_run": ran if len(ran) < 10 else len(ran),
				 "failed": failed})
	(out / "run_info.json").write_text(json.dumps(info, indent=1))
	print(f"{datetime.now():%H:%M:%S} ALL FINISHED: {len(ALONE) + len(queue)} tasks, {len(ran)} run, "
		  f"{len(failed)} failed {failed}", flush=True)
	return 0 if not failed else 2


if __name__ == "__main__":
	sys.exit(main())
