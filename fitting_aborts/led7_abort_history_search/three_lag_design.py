"""Original session-local CSV design for the explicit three-lag LED7 abort models."""
import numpy as np
import pandas as pd

current = ["trial_position", "LED_trial", "log1p_time_to_CNP"]
history = ["aborted", "rewarded", "in_port_light", "timed_fix", "timed_MT"]
two_lags = current + ["older_abort_fraction"] + [f"{v}_t{k}" for k in (1, 2) for v in history]
three_lags = two_lags + [f"{v}_t3" for v in history]

# %% Use original trial IDs within a session, including earlier qualifying outcomes outside the scoring rows.
def session_design(raw, test_trials):
    observed = raw.set_index("trial", verify_integrity=True).sort_index()
    rows = observed.reindex(range(int(observed.index.min()), int(observed.index.max()) + 1))
    abort = rows.abort_event.eq(3)
    valid = rows.success.isin([-1, 1])
    known = abort | valid
    assert not (abort & valid).any()
    known_led = rows.LED_trial.eq(0) | (rows.LED_trial.eq(1) & rows.LED_onset_time.notna()
                & rows.timed_fix.notna() & rows.timed_fix.ne(rows.LED_onset_time))
    in_port_light = (rows.LED_trial.eq(1) & rows.timed_fix.gt(rows.LED_onset_time)).where(known_led)
    lag_values = pd.DataFrame({
        "aborted": abort, "rewarded": rows.success.eq(1), "in_port_light": in_port_light,
        "timed_fix": rows.timed_fix, "timed_MT": rows.timed_MT.where(valid, 0),
    }, index=rows.index).astype(float)
    older_n = known.cumsum().shift(4, fill_value=0)
    older_aborts = abort.cumsum().shift(4, fill_value=0)
    frame = pd.DataFrame({
        "trial_position": rows.index - rows.index[0], "LED_trial": rows.LED_trial,
        "log1p_time_to_CNP": np.log1p(rows.time_to_CNP),
        "older_abort_fraction": older_aborts / older_n.where(older_n.gt(0)),
        "older_trials": older_n, "abort": abort.astype(int),
    }, index=rows.index)
    for lag in (1, 2, 3):
        assert known.shift(lag, fill_value=False).loc[test_trials].all()
        frame = frame.join(lag_values.shift(lag).add_suffix(f"_t{lag}"))
    return frame.loc[test_trials]
