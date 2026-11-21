"""Time taken to enter the center port on the current trial, known at fixation entry."""

import numpy as np
import pandas as pd


def make_features(rows, raw):
    keys = ["session", "trial"]
    entry = raw.set_index(keys, verify_integrity=True).time_to_CNP.reindex(
        pd.MultiIndex.from_frame(rows[keys])).to_numpy()
    assert np.isfinite(entry).all() and (entry >= 0).all()
    return pd.DataFrame({"log1p_entry_latency_s": np.log1p(entry)}, index=rows.index)
