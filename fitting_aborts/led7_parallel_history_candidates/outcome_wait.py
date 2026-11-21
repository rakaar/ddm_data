"""Different post-sound RT slopes after a correct or incorrect preceding choice."""

import pandas as pd


def make_features(rows, raw):
    previous_ids = pd.MultiIndex.from_arrays(
        [rows.session, rows.trial - 1], names=["session", "trial"])
    previous = raw.set_index(["session", "trial"], verify_integrity=True).reindex(previous_ids)
    previous.index = rows.index
    assert previous.timed_fix.eq(rows.previous_timed_fix_s).all()
    prior_rt = previous.timed_fix - previous.intended_fix
    correct = previous.success.eq(1)
    incorrect = previous.success.eq(-1)
    assert correct.eq(rows.previous_outcome.eq("correct")).all()
    assert incorrect.eq(rows.previous_outcome.eq("incorrect")).all()
    assert prior_rt[correct | incorrect].between(0, 1).all()
    # The existing total-hold predictor already includes this interval. These two
    # increments free its slope for previous choices, relative to pre-sound waiting.
    return pd.DataFrame({
        "post_sound_rt_after_correct": prior_rt.where(correct, 0.),
        "post_sound_rt_after_incorrect": prior_rt.where(incorrect, 0.),
    }, index=rows.index)
