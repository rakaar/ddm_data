"""A longer within-session history of aborts, disjoint from the t−1 through t−3 terms."""

import numpy as np
import pandas as pd
from scipy.signal import lfilter


# %% Fixed before evaluating any held-out predictions
FIRST_LAG = 4
HALF_LIFE_TRIALS = 5


def make_features(rows, raw):
    """Estimate the recent abort fraction through t−4 with a five-trial half-life."""
    decay = 0.5 ** (1 / HALF_LIFE_TRIALS)
    fraction = pd.Series(0.5, index=rows.index, name="longer_abort_fraction")
    recordings = raw.groupby("session")
    for session, targets in rows.groupby("session", sort=False):
        recording = recordings.get_group(session)
        first_trial = int(recording.trial.min())
        offsets = recording.trial.to_numpy(dtype=int) - first_trial
        abort = recording.abort_event.eq(3)
        observed = abort | recording.success.isin([-1, 1])
        # Missing trial IDs and other outcomes advance the clock but add no evidence.
        impulses = np.zeros((offsets.max() + 1, 2))
        impulses[offsets, 0] = abort
        impulses[offsets, 1] = observed
        totals = lfilter([1.0], [1.0, -decay], impulses, axis=0)
        cutoff = targets.trial.to_numpy(dtype=int) - first_trial - FIRST_LAG
        has_history = cutoff >= 0
        n_abort, n_observed = totals[cutoff[has_history]].T
        # Half an abort and half a valid as fixed pseudocounts; no fit or look-ahead at session start.
        fraction.loc[targets.index[has_history]] = (0.5 + n_abort) / (1.0 + n_observed)
    return fraction.to_frame()
