"""Data and splits for v11, the corrected protocol (November 2026).

What changes against v06-v09 (the defect codes are those of Table 16 of the
dissertation):

- Labels (D12). v06's rules left 14 healthy controls unlabelled: the 12 blood
  controls (titles ``Normal_NoPAH_PatNN``, no characteristics fields) and the
  two biopsies of ``MH_Norm_10`` ("normal" only in the tissue field). Without
  the blood controls, 42 blood cases faced no blood control. The corrected
  rule labels all 280 samples of the platform: 228 cases, 52 controls
  (12 blood, 13 oesophagus, 27 skin). The 13 oesophagus controls are reflux
  patients (GERD), as before.
- Patients (D17). The 280 samples come from far fewer people: skin biopsies
  at several sites and time points, upper and lower oesophagus, repeated
  blood draws. ``patient_v11`` derives a patient key from the sample title;
  every split below keeps all samples of a patient on one side.
- Samples are selected with a mask, not by truncating the label vector (D1).

The global, unsupervised stages (log2, quantile normalisation, variance
filter) are the same as in v06 and still see all samples; they are a
disclosed grade-L1 dependence, not part of this correction.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import QuantileTransformer

_THIS = Path(__file__).resolve().parent
sys.path.insert(0, str(_THIS.parent / "v06"))
from preprocess_gse76809 import DATA_DIR  # noqa: E402

SEED = 2026
N_FEATURES = 16
PCA_COMPONENTS = 6
# Kernel inputs are scaled to [0, sqrt(2*pi)], so that the product of two
# coordinates in the ZZ terms of the feature map stays below 2*pi (D5).
PCA_RANGE = float(np.sqrt(2.0 * np.pi))
N_SPLITS = 5

EXPECTED_COUNTS = {"samples": 280, "cases": 228, "controls": 52}
EXPECTED_CONTROLS_BY_TISSUE = {"blood": 12, "oesophagus": 13, "skin": 27}


# --------------------------------------------------------------------------- #
# Labels, tissue, patient
# --------------------------------------------------------------------------- #

def label_v11(row) -> int:
	"""1 = systemic sclerosis, 0 = control, -1 = unlabelled.

	v06's rules, with the control markers it missed added first.
	"""
	title = str(row["title"]).lower()
	disease = str(row["disease state"]).lower()
	sample_type = str(row["sample type"]).lower()
	case_ctrl = str(row["case/control"]).lower()
	tissue = str(row["tissue"]).lower()

	if ("normal" in disease or "normal" in sample_type or case_ctrl == "control"
			or "normal" in tissue
			or title.startswith(("normal_", "mh_norm_", "normucl"))
			or re.match(r"(nor|nl)\d", title)):
		return 0
	if any(k in title for k in ["ssc", "dssc", "lssc", "rit", "nonrit"]):
		return 1
	if "sclerosis" in disease or "scleroderma" in disease or "ssc" in disease:
		return 1
	if case_ctrl == "case" or "ssc" in sample_type:
		return 1
	if "morph" in title:
		return 1
	return -1


def tissue_v11(title: str, tissue_field) -> str:
	t = str(tissue_field).lower()
	if "esoph" in t:
		return "oesophagus"
	if "skin" in t:
		return "skin"
	if re.match(r"(lssc|normal)_(no)?pah_pat", title.lower()):
		return "blood"           # the PBMC series has no tissue field
	raise ValueError(f"no tissue for sample {title!r} (tissue field {tissue_field!r})")


# One rule per sub-series. The key keeps the label group where the numbering
# is per group (the blood series has both LSSC_..._Pat19 and Normal_..._Pat19).
_PATIENT_RULES = [
	(r"^(lssc|normal)_(?:no)?pah_pat(\d+)",
	 lambda m: f"blood:{'ssc' if m[1] == 'lssc' else 'normal'}:{int(m[2])}"),
	(r"^gerd_(\d+)_", lambda m: f"oesophagus:control:{int(m[1])}"),
	(r"^ssceso_(\d+)_", lambda m: f"oesophagus:ssc:{int(m[1])}"),
	# Mycophenolate study: baseline, 6, 12 and 24 months, two sites, across
	# two GEO sub-series (the 24-month one has no "subject" field).
	(r"^sscmh_(\d+)_", lambda m: f"skin:sscmh:{int(m[1])}"),
	(r"^sscreg_(\d+)", lambda m: f"skin:sscreg:{int(m[1])}"),
	(r"^mh_norm_(\d+)", lambda m: f"skin:mhnorm:{int(m[1])}"),
	(r"^mh_s(\d+)", lambda m: f"skin:mhs:{int(m[1])}"),
	(r"^(?:lcssc|norm)uclccws(\d+)", lambda m: f"skin:ucl:{int(m[1])}"),
]


def patient_v11(title: str) -> str:
	t = str(title).lower()
	for pattern, key in _PATIENT_RULES:
		m = re.match(pattern, t)
		if m:
			return key(m)
	raise ValueError(f"no patient rule matches sample title {title!r}")


# --------------------------------------------------------------------------- #
# Loading (with a cache of the preprocessed matrix)
# --------------------------------------------------------------------------- #

def _load_from_csv() -> dict:
	expr = pd.read_csv(DATA_DIR / "GSE76809_expression_matrix.csv",
					   index_col=0, low_memory=False)
	meta = pd.read_csv(DATA_DIR / "GSE76809_metadata.csv")
	meta = meta[meta["platform"] == "GPL6480"].copy()
	meta["label"] = meta.apply(label_v11, axis=1)
	meta = meta[(meta["label"] >= 0) & meta["sample_id"].isin(expr.columns)]
	meta = meta.reset_index(drop=True)

	X = expr[meta["sample_id"].values].T          # rows follow meta: mask, not truncation (D1)
	X = X.dropna(axis=1)
	n_probes_complete = X.shape[1]
	X_min = X.min().min()
	if X_min <= 0:
		X = X - X_min + 1
	X = np.log2(X + 1)
	qt = QuantileTransformer(n_quantiles=min(100, X.shape[0]),
							 output_distribution="normal", random_state=SEED)
	X = pd.DataFrame(qt.fit_transform(X), index=X.index, columns=X.columns)
	variances = X.var(axis=0)
	X = X.loc[:, variances > variances.quantile(0.50)]

	# Plain numpy string arrays (pandas 3 string columns would be saved as
	# object arrays, which np.load refuses without pickle).
	def strings(values):
		return np.array([str(v) for v in values], dtype=str)

	return {
		"X": np.asarray(X.values, dtype=np.float64),
		"probe_ids": strings(X.columns),
		"y": np.asarray(meta["label"].values, dtype=np.int64),
		"sample_id": strings(meta["sample_id"]),
		"title": strings(meta["title"]),
		"tissue": strings(tissue_v11(t, f) for t, f in zip(meta["title"], meta["tissue"])),
		"patient": strings(patient_v11(t) for t in meta["title"]),
		"n_probes_complete": np.int64(n_probes_complete),
	}


def load(cache_path: Path | None = None) -> dict:
	"""The preprocessed matrix and the per-sample annotations, checked.

	With ``cache_path`` the result is read from / written to an .npz file, so
	that parallel tasks do not each parse the 194 MB expression CSV.
	"""
	if cache_path is not None and Path(cache_path).exists():
		with np.load(cache_path, allow_pickle=False) as z:
			data = {k: z[k] for k in z.files}
	else:
		data = _load_from_csv()
		if cache_path is not None:
			Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
			np.savez_compressed(cache_path, **data)
	check(data)
	data["strat"] = np.array([f"{l}|{t}" for l, t in zip(data["y"], data["tissue"])])
	return data


def check(data: dict) -> None:
	"""Fail loudly if the labels or the patient keys are not as documented."""
	y, tissue, patient = data["y"], data["tissue"], data["patient"]
	counts = {"samples": len(y), "cases": int((y == 1).sum()), "controls": int((y == 0).sum())}
	assert counts == EXPECTED_COUNTS, f"label counts {counts} != {EXPECTED_COUNTS}"
	ctrl = {t: int(((y == 0) & (tissue == t)).sum()) for t in EXPECTED_CONTROLS_BY_TISSUE}
	assert ctrl == EXPECTED_CONTROLS_BY_TISSUE, f"controls by tissue {ctrl}"
	for p in np.unique(patient):
		labels = np.unique(y[patient == p])
		assert len(labels) == 1, f"patient {p} has both labels"
		tissues = np.unique(tissue[patient == p])
		assert len(tissues) == 1, f"patient {p} spans tissues {tissues}"


def describe(data: dict) -> dict:
	y, tissue, patient = data["y"], data["tissue"], data["patient"]
	out = {"samples": int(len(y)), "patients": int(len(np.unique(patient))),
		   "probes_after_filter": int(data["X"].shape[1]),
		   "probes_without_missing": int(data["n_probes_complete"]), "by_tissue": {}}
	for t in sorted(np.unique(tissue)):
		m = tissue == t
		out["by_tissue"][t] = {
			"cases": int((y[m] == 1).sum()), "controls": int((y[m] == 0).sum()),
			"case_patients": int(len(np.unique(patient[m & (y == 1)]))),
			"control_patients": int(len(np.unique(patient[m & (y == 0)]))),
		}
	sizes = pd.Series(patient).value_counts()
	out["samples_per_patient"] = {int(k): int(v) for k, v in sizes.value_counts().sort_index().items()}
	out["control_patients"] = int(len(np.unique(patient[y == 0])))
	return out


# --------------------------------------------------------------------------- #
# Splits (all by patient)
# --------------------------------------------------------------------------- #

def _assert_disjoint(groups, a, b, what):
	shared = set(groups[a]) & set(groups[b])
	assert not shared, f"{what}: {len(shared)} patients on both sides"


def holdout_split(data: dict, seed: int = SEED):
	"""About one fifth of the patients as the held-out test set.

	Stratified on label x tissue, grouped by patient. With whole patients of
	up to 8 samples the five candidate folds cannot be made identical (9 to 12
	controls, 2 to 4 of them from the oesophagus), so the fold is chosen by a rule that
	looks only at labels, tissues and sizes, never at a model: the one whose
	controls per tissue are closest to one fifth of the totals, with the
	distance of its size from 56 samples (one fifth of 280) as a tie-breaker.
	Returns (pool, test) as indices into the full arrays.
	"""
	y, tissue = data["y"], data["tissue"]
	target = {t: n / N_SPLITS for t, n in EXPECTED_CONTROLS_BY_TISSUE.items()}
	sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
	best = None
	for pool, test in sgkf.split(data["X"], data["strat"], groups=data["patient"]):
		dev = sum((int(((y[test] == 0) & (tissue[test] == t)).sum()) - target[t]) ** 2
				  for t in target)
		dev += ((len(test) - len(y) / N_SPLITS) / 10.0) ** 2
		if best is None or dev < best[0]:
			best = (dev, pool, test)
	_, pool, test = best
	_assert_disjoint(data["patient"], pool, test, "held-out split")
	return np.sort(pool), np.sort(test)


def cv_folds(data: dict, pool: np.ndarray, repeat: int, seed: int = SEED):
	"""The 5 folds of repeat ``repeat`` on the training pool.

	Returns a list of (train, val) index arrays into the full arrays.
	"""
	sgkf = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True,
								random_state=seed + 1 + repeat)
	folds = []
	for tr, va in sgkf.split(pool, data["strat"][pool], groups=data["patient"][pool]):
		tr, va = pool[tr], pool[va]
		_assert_disjoint(data["patient"], tr, va, f"repeat {repeat}")
		assert len(np.unique(data["y"][va])) == 2, f"repeat {repeat}: a fold lacks a class"
		folds.append((np.sort(tr), np.sort(va)))
	return folds


def inner_split(y: np.ndarray, groups: np.ndarray, seed: int):
	"""Split a training set into a fitting part and an early-stopping part.

	About one fifth of the patients go to the early-stopping part. The first
	of the five candidate splits whose stopping part contains both classes is
	used. Returns relative indices (fit, stop).
	"""
	sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
	for fit, stop in sgkf.split(np.zeros(len(y)), y, groups=groups):
		if len(np.unique(y[stop])) == 2 and len(np.unique(y[fit])) == 2:
			_assert_disjoint(groups, fit, stop, "inner split")
			return np.sort(fit), np.sort(stop)
	raise ValueError("no inner split with both classes on both sides")


def stratified_fraction(y: np.ndarray, frac: float, rng: np.random.RandomState,
						min_per_class: int = 3) -> np.ndarray:
	"""Relative indices of a random subset with the class ratio of ``y``."""
	out = []
	for c in (0, 1):
		idx = np.where(y == c)[0]
		n = len(idx) if frac >= 1.0 else max(min_per_class, int(round(frac * len(idx))))
		out.append(rng.choice(idx, n, replace=False) if n < len(idx) else idx)
	return np.sort(np.concatenate(out))


# --------------------------------------------------------------------------- #
# Seeds of the neural trainings
# --------------------------------------------------------------------------- #
# The same seed is used for the VQC and the MLP of a split, for the inner
# early-stopping split, and for the 2x2 projection variants of the ablation
# (arm 0); the four fixed encodings use arms 1-4.

ABLATION_ARMS = {
	"data_reuploading": 0, "reuploading_frozen": 0,
	"projection_once": 0, "projection_once_frozen": 0,
	"angle": 1, "dense_angle": 2, "amplitude": 3, "iqp": 4,
}


def cv_seed(repeat: int, fold: int, arm: int = 0) -> int:
	return SEED + 100_000 + 1000 * repeat + 10 * fold + arm


def holdout_seed(rep: int) -> int:
	return SEED + 200_000 + rep


def curve_seed(fraction_idx: int, rep: int) -> int:
	return SEED + 300_000 + 100 * fraction_idx + rep
