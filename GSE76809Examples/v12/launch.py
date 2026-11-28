"""Run all tasks of v12 with a pool of single-threaded workers.

  python launch.py --out results --workers 14
  python launch.py --out smoke --smoke          # one task of each kind, 4 epochs

The fast tasks go first (probes, kernel matrices, the random projection, the
classical models without the follow-up biopsies), then the circuit trainings
and the quantum kernels. A task whose result file exists is skipped, so an
interrupted run resumes. Each task's console output goes to logs/<task>.log.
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


def part_path(out: Path, task: str) -> Path:
	return out / "parts" / (task.replace(":", "_") + ".json")


def all_tasks():
	fast = (["probes", "kernel:holdout"] + [f"kernel:r{r}:k{k}" for r, k in CV]
			+ [f"ctl:random_projection:r{r}:k{k}" for r, k in CV]
			+ [f"sens:r{r}:k{k}:other" for r, k in CV] + ["sens:holdout:classical"])
	slow = (["ctl:reference:r0:k0"]
			+ [f"ctl:no_entangler:r{r}:k{k}" for r, k in CV]
			+ [f"sens:r{r}:k{k}:{what}" for r, k in CV for what in ("vqc", "qk")]
			+ [f"sens:holdout:neural:s{s}" for s in range(5)] + ["sens:holdout:qk"])
	return fast + slow


def smoke_tasks():
	return ["probes", "kernel:r0:k0", "ctl:random_projection:r0:k0",
			"ctl:reference:r0:k0", "ctl:no_entangler:r0:k0",
			"sens:r0:k0:other", "sens:r0:k0:vqc", "sens:r0:k0:qk",
			"sens:holdout:classical", "sens:holdout:neural:s0"]


def record_run_info(out: Path, args):
	repo = _THIS.parent.parent
	info = {"started": datetime.now().isoformat(timespec="seconds"),
			"workers": args.workers, "smoke": args.smoke, "python": sys.executable,
			"command": " ".join(sys.argv)}
	try:
		info["git_head"] = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
										  capture_output=True, text=True).stdout.strip()
		# v12 is new at the time of its run; the diff shows that v06 to v11 are untouched.
		diff = subprocess.run(["git", "-C", str(repo), "status", "--short", "--",
							   "GSE76809Examples"], capture_output=True, text=True).stdout
		info["git_status_of_examples"] = diff.splitlines()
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

	queue = smoke_tasks() if args.smoke else all_tasks()
	failed = []
	with ThreadPoolExecutor(max_workers=args.workers) as pool:
		for task, status, _ in pool.map(run, queue):
			if status.startswith("FAIL"):
				failed.append(task)
	info = json.loads((out / "run_info.json").read_text())
	info.update({"finished": datetime.now().isoformat(timespec="seconds"),
				 "tasks": len(queue), "failed": failed})
	(out / "run_info.json").write_text(json.dumps(info, indent=1))
	print(f"{datetime.now():%H:%M:%S} ALL FINISHED: {len(queue)} tasks, "
		  f"{len(failed)} failed {failed}", flush=True)
	return 0 if not failed else 2


if __name__ == "__main__":
	sys.exit(main())
