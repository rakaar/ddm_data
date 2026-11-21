"""An abort at t-2/t-3 during which the animal experienced the LED in the port."""

import numpy as np
import pandas as pd


def make_features(rows, raw):
    record = raw.set_index(["session", "trial"], verify_integrity=True)
    lit_abort = np.zeros(len(rows), dtype=bool)
    for lag in (2, 3):
        ids = pd.MultiIndex.from_arrays([rows.session, rows.trial - lag], names=record.index.names)
        previous = record.reindex(ids)
        is_abort = previous.abort_event.eq(3)
        assert (is_abort | previous.success.isin([-1, 1])).all()
        on_abort = previous.LED_trial.eq(1) & is_abort
        relative_exit = previous.timed_fix - previous.LED_onset_time
        assert relative_exit.loc[on_abort].notna().all() and relative_exit.loc[on_abort].ne(0).all()
        lit_abort |= (on_abort & relative_exit.gt(0)).to_numpy()
    assert not (lit_abort & rows.older_abort.eq(0).to_numpy()).any()
    return pd.DataFrame({"earlier_lit_abort": lit_abort.astype(int)}, index=rows.index)
