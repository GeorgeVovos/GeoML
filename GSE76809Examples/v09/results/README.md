# v09 results

The files in this folder are the **seeded run of 17 November 2026**. It is the first run of the ablation with the current code. That code has two changes made after the earlier run: deterministic seeding, and `tanh` bounding of the inputs of the angle, dense-angle and IQP encodings.

| File | Content |
|---|---|
| `v09_encoding_ablation.json` | Final results: five encodings, 5-fold cross-validation, contrasts against data re-uploading |
| `part_<encoding>/` | Output of the five processes, one per encoding (`--encodings <encoding>`) |
| `v09_encoding_ablation_partial_merged.json` | The five per-encoding checkpoints merged. The driver computed the final file from it, without training again. |
| `logs/` | Console output of the five processes and of the merge step (the error output, only library warnings, is in `.gitignore`) |
| `commands.txt` | The exact commands |
| `run_info.txt` | Machine, git commit, environment variables, SHA-256 of the data files |
| `pip_freeze.txt`, `conda_list.txt`, `conda_explicit.txt` | Package versions of the conda environment `jup` |
| `code_changes.patch`, `seed_utils.py` | The uncommitted code changes the run used |

The merged checkpoint was renamed from `v09_encoding_ablation_partial.json` on purpose. `compare_encodings.py` resumes from a file with that name in its output folder, so leaving it here would make a plain re-run skip all training.

The processes wrote to `results/seeded_20261117/` and were moved here afterwards, which is why `commands.txt` still shows that path. The seed of a training depends only on the fold and the encoding, so the merged file equals one run over all five encodings.

## `control_no_tanh_20261117/`

A control run with the same seeds and the `tanh` bounding switched off (`--no-tanh`). It shows that the bounding, not the seed, explains the difference from the earlier run. See its README.

## `old/`

`old/v09_encoding_ablation.json` is the earlier, unseeded run without `tanh` bounding, which the dissertation cited until 17 November 2026. The `dense_angle` arm in it was run separately, later.
