"""Seeding helpers shared by the experiment drivers (v06, v07, v08, v09).

Why this exists
---------------
Up to November 2026 the metadata field ``"seed": 2026`` only described the
preprocessing and the scikit-learn / XGBoost / SMOTE ``random_state``
arguments. PyTorch was never seeded in v06, v07 and (for the MLP) v08, so
the weight initialisation, the batch shuffling and the dropout masks of the
two neural models (VQC and MLP) changed from run to run. Five runs of the
same VQC on the same folds gave mean AUCs between 0.78 and 0.83.

The convention used from now on
-------------------------------
1. Every driver calls ``seed_everything(SEED)`` once, before any work.
2. Every training of a neural model receives an explicit ``init_seed``.
   The training function calls ``torch.manual_seed(init_seed)`` just before
   it builds the model, so the initial weights, the shuffling and the
   dropout of that training depend on ``init_seed`` only -- not on which
   models ran before it, nor on the order of the stages.
3. The seed of a training is a fixed function of *what* is being trained:

   ===========================  =======================================
   cross-validation, fold k     ``SEED + 1000*k + arm``  (k = 0..4)
   held-out run                 ``SEED + 5000``
   learning curve               ``SEED + 10000 + 100*fraction_idx + rep``
   ===========================  =======================================

   ``arm`` is 0 for the main model (the data-reuploading VQC, and the MLP
   that is paired with it). The encoding ablation (v09) uses arm 0 for its
   reference encoding and arms 1..4 for the fixed encodings, so its
   reference arm is trained from exactly the same seed as the VQC of v06
   and v07 on the same fold.

Consequence: v06 (cross-validation stage), v07 and the reference arm of v09
train the same model, on the same fold, from the same seed, and must report
the same AUC.
"""

from __future__ import annotations

import os
import random

import numpy as np

SEED = 2026

# Arm indices for the cross-validation seeds. The reference arm (the model of
# the main comparison) is 0; the fixed encodings of the ablation follow in the
# order of v09/quantum_encodings.ENCODINGS.
REFERENCE_ARM = 0
ENCODING_ARMS = {
	"data_reuploading": 0,
	"angle": 1,
	"dense_angle": 2,
	"amplitude": 3,
	"iqp": 4,
}


def seed_everything(seed: int = SEED) -> None:
	"""Seed Python, NumPy and PyTorch, and ask PyTorch for deterministic kernels.

	Same behaviour as the ``seed_everything`` that v09 and v06B already define.
	"""
	import torch

	os.environ["PYTHONHASHSEED"] = str(seed)
	random.seed(seed)
	np.random.seed(seed)
	torch.manual_seed(seed)
	if torch.cuda.is_available():
		torch.cuda.manual_seed_all(seed)
	# Best-effort deterministic kernels; CPU default.qubit is already deterministic.
	torch.use_deterministic_algorithms(True, warn_only=True)


def fold_init_seed(fold_idx: int, arm: int = REFERENCE_ARM, base: int = SEED) -> int:
	"""Seed of a neural-model training on cross-validation fold ``fold_idx`` (0-based)."""
	return int(base + 1000 * int(fold_idx) + int(arm))


def holdout_init_seed(base: int = SEED) -> int:
	"""Seed of the neural-model trainings of the held-out (80/20) run."""
	return int(base + 5000)


def curve_init_seed(fraction_idx: int, repeat: int, base: int = SEED) -> int:
	"""Seed of a neural-model training in the learning curve.

	``fraction_idx`` is the position of the data fraction in the list of
	fractions, ``repeat`` the 0-based repetition. At the 100% fraction the
	three repetitions use the same training rows, so the seed is the only
	thing that distinguishes them.
	"""
	return int(base + 10000 + 100 * int(fraction_idx) + int(repeat))


def describe_seeding() -> dict:
	"""Short description stored in the metadata of every results file."""
	return {
		"base_seed": SEED,
		"torch_seeded": True,
		"cv_fold_init_seed": "SEED + 1000*fold_idx + arm (arm 0 = main model)",
		"holdout_init_seed": holdout_init_seed(),
		"learning_curve_init_seed": "SEED + 10000 + 100*fraction_idx + repeat",
	}
