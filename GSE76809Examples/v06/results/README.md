# v06 results

The files in this folder are the **seeded run of 17 November 2026**. The dissertation quotes these numbers as "the original protocol", for comparison; the experiment that it reports is v11.

| File | Content |
|---|---|
| `v06_comparison_results.json` | Final results: 5-fold cross-validation, held-out run, learning curves, statistical tests. Merged from the two files below. |
| `v06_comparison_results__holdout-cv.json` | Output of `--stages holdout cv` |
| `v06_comparison_results__curves.json` | Output of `--stages curves` |
| `logs/` | Console output of both processes (the error output, only library warnings, is in `.gitignore`) |
| `commands.txt` | The exact commands |
| `run_info.txt` | Machine, git commit, environment variables, SHA-256 of the data files |
| `pip_freeze.txt`, `conda_list.txt`, `conda_explicit.txt` | Package versions of the conda environment `jup` |
| `code_changes.patch`, `seed_utils.py` | The uncommitted code changes the run used (seeding, `--out-dir`, `--stages`) |

The two stages ran in parallel, one CPU thread each, and wrote to `results/seeded_20261117/`. Afterwards the files were moved here, which is why `commands.txt` still shows that path. Every training has its own seed (`shared/seed_utils.py`), so the merged file equals one full run.

## `old/`

`old/v06_comparison_results.json` is the earlier, unseeded run that the dissertation cited until 17 November 2026. That file was rebuilt from a console log, and its statistics section holds only the uncorrected tests.
