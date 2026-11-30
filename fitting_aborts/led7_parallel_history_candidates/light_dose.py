"""Time spent in the center port during the previous assigned LED pulse."""

import numpy as np
import pandas as pd


def make_features(rows, raw):
    """Add one duration slope alongside the baseline previous-exposure indicator."""
    ids = pd.MultiIndex.from_arrays([rows.session, rows.trial - 1], names=["session", "trial"])
    prev = raw.set_index(["session", "trial"], verify_integrity=True).reindex(ids)
    overlap = (prev.timed_fix - prev.LED_onset_time).clip(lower=0)
    # Use the nominal protocol: type 7 illumination ends at port departure;
    # the programmed window is one second in types 8 and 9. The standardized
    # onset is fixation-referenced. In type 9 the raw LED_duration column can
    # include an additional timing offset, so use the protocol duration here.
    s, = rows.session_type.unique()
    if s in (8, 9):
        overlap = overlap.clip(upper=1.0)
    previous_in_port_led_s = overlap.where(prev.LED_trial.eq(1), 0).to_numpy()
    assert np.isfinite(previous_in_port_led_s).all()
    np.testing.assert_array_equal(previous_in_port_led_s > 0, rows.previous_in_port_light)
    return pd.DataFrame({"previous_in_port_led_s": previous_in_port_led_s}, index=rows.index)
