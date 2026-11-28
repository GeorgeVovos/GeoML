# v07 results

The files in this folder are the **seeded run of 17 November 2026** (`--datasets GSE76809`).

| File | Content |
|---|---|
| `v07_cross_dataset_results.json` | 5-fold cross-validation of the six models on GSE76809, with the comparisons against the logistic regression |
| `logs/` | Console output (the error output, only library warnings, is in `.gitignore`) |
| `commands.txt` | The exact command |
| `run_info.txt` | Machine, git commit, environment variables, SHA-256 of the data files |
| `pip_freeze.txt`, `conda_list.txt`, `conda_explicit.txt` | Package versions of the conda environment `jup` |
| `code_changes.patch`, `seed_utils.py` | The uncommitted code changes the run used |

The run wrote to `results/seeded_20261117/` and was moved here afterwards, which is why `commands.txt` still shows that path. v07 uses the same folds and the same seeds as v06, so its per-fold values equal the cross-validation of `../../v06/results/v06_comparison_results.json`.

## `old/`

- `old/v07_cross_dataset_results.json` is the earlier, unseeded run.
- `old/rerun_unseeded_20261117/` is a second unseeded run, made on 16–17 November 2026 before the seeding was added. It shows how much the quantum classifier and the MLP moved between unseeded runs.
