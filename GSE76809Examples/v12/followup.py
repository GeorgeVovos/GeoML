"""The follow-up biopsies of the mycophenolate study, a sub-series of GSE76809.

The titles of the study's skin biopsies are

  SScMH_<patient>_base_<site>        taken before the treatment (46 samples)
  SScMH_<patient>_<months>mo_<site>  taken 6, 12 or 24 months later (84)

The metadata mark 50 of the 130 as treated, 20 of them baseline biopsies, and
give no treatment field for 54 of the follow-up biopsies, so the samples that
were taken under treatment cannot be listed exactly. The 84 follow-up biopsies
are every sample that can have been: the sensitivity analysis removes them
all and keeps the baseline biopsies.
"""

import re

import numpy as np

FOLLOW_UP = re.compile(r"^SScMH_\d+_\d+mo_", re.I)
BASELINE = re.compile(r"^SScMH_\d+_base_", re.I)
N_FOLLOW_UP, N_BASELINE = 84, 46


def mask(titles, y, tissue=None):
	"""True for the follow-up biopsies. Checks their number, label and tissue."""
	fu = np.array([bool(FOLLOW_UP.match(str(t))) for t in titles])
	base = np.array([bool(BASELINE.match(str(t))) for t in titles])
	y = np.asarray(y)
	assert int(fu.sum()) == N_FOLLOW_UP and int(base.sum()) == N_BASELINE, "unexpected titles"
	assert bool(np.all(y[fu] == 1)), "a follow-up biopsy is not a case"
	if tissue is not None:
		assert bool(np.all(np.asarray(tissue)[fu] == "skin")), "a follow-up biopsy is not skin"
	return fu
