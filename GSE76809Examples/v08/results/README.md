# v08 results

The files in this folder are the **seeded run of 17 November 2026**. Its design is the same as the earlier run: 10 and 20 samples per class, 20 subsampling seeds, 3 initialisation seeds for the quantum classifier, quantum kernel skipped.

| File | Content |
|---|---|
| `v08_sample_efficiency.json` | Final results for both sizes, merged from `n10/` and `n20/` |
| `n10/`, `n20/` | Output of the two processes (`--n-per-class 10` and `--n-per-class 20`) |
| `logs/` | Console output of both processes (the error output, only library warnings, is in `.gitignore`) |
| `commands.txt` | The exact commands |
| `run_info.txt` | Machine, git commit, environment variables, SHA-256 of the data files |
| `pip_freeze.txt`, `conda_list.txt`, `conda_explicit.txt` | Package versions of the conda environment `jup` |
| `code_changes.patch`, `seed_utils.py` | The uncommitted code changes the run used (fixed MLP seed, `--out-dir`) |

The two processes wrote to `results/seeded_20261117/` and were moved here afterwards, which is why `commands.txt` still shows that path. The subsamples come from fixed seeds, so the merged file equals one run over both sizes.

## `old/`

`old/` holds the earlier run (`v08_sample_efficiency.json`, its batch file and its logs). Its quantum classifier, SVM and logistic regression values are identical to the new run. Only the MLP, which had no fixed seed, and XGBoost differ, both by 0.008 or less.
