# v09 control run without tanh (17 November 2026)

This control measures the effect of the `tanh` bounding alone. It is the seeded v09 run of the folder above, with one change: the bounding of the angle, dense-angle and IQP inputs is switched off (`--no-tanh`). Code, environment, folds and seeds are the same.

| File | Content |
|---|---|
| `v09_encoding_ablation.json` | Final results: the three control arms and the contrasts against data re-uploading. Data re-uploading and amplitude do not use the bounding, so their values are copied from the seeded run. |
| `part_angle/`, `part_dense_angle/`, `part_iqp/` | Output of the three control processes (`--no-tanh --encodings <encoding>`) |
| `check_with_tanh_angle/` | The angle arm repeated with the bounding. It equals `../part_angle` exactly, which shows that the switch is the only difference. |
| `v09_encoding_ablation_partial_merged.json` | The merged checkpoint the final file was computed from. It was renamed so that a plain re-run does not resume from it. |
| `logs/` | Console output (the error output, empty for this run, is in `.gitignore`) |
| `commands.txt`, `run_info.txt`, `code_changes.patch`, `seed_utils.py` | Commands, machine and environment, and the uncommitted code changes |

## Result

| Encoding | Without tanh (this run) | With tanh (`../`) | Earlier unseeded run without tanh (`../old/`) |
|---|---|---|---|
| Angle | 0.5526 | 0.7557 | 0.5476 |
| Dense angle | 0.5059 | 0.7594 | 0.4865 |
| IQP-type | 0.6661 | 0.7871 | 0.6477 |

The bounding raises the three encodings by 0.12 to 0.25 and improves them in 14 of 15 folds. Without it, the earlier result replicates within 0.02. The large deficit of these encodings in the earlier ablation was therefore a scaling artefact.
