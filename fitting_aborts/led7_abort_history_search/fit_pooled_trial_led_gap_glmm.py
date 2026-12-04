# %%
"""Compare trial-level pooled abort GLMMs with and without the completed LED-free gap."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# %% Parameters and original scored trial keys
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RESULTS = HERE / "results"
OUT = RESULTS / "pooled_trial_led_gap_glmm"
RATS = [92, 93, 98, 99, 100, 103]
KEY = ["animal", "session", "trial"]
SEED = 20261204
reference = pd.read_csv(RESULTS / "history_trial_fraction_log_entry_time_six_rats/heldout_probabilities.csv.gz",
                        usecols=["session_type", *KEY, "abort", "led"])
assert sorted(reference.animal.unique()) == RATS
types = (7, 8, 9)
frames, fold_sizes = [], []

# %% Select the same rows, attach original t-1 by ID, and calculate the full gap.
for st in types:
    columns = KEY + ["training_level", "session_type", "LED_trial", "trial_start", "time_to_CNP", "timed_fix",
                     "intended_fix", "LED_duration", "success", "abort_event"]
    raw = pd.read_csv(ROOT / f"raw_data/LED7_s{st}.csv", usecols=columns, float_precision="round_trip")
    raw = raw.loc[raw.animal.isin(RATS)]
    assert raw.training_level.eq(16).all() and raw.session_type.eq(st).all()
    juan = pd.read_csv(ROOT / f"juan_LED7_csvs_sess_type/outLED7_sess_type_{st}.csv",
                       usecols=KEY + ["LED_onset"], float_precision="round_trip")
    raw = raw.merge(juan.rename(columns={"LED_onset": "LED_onset_wrt_fix"}), on=KEY,
                    how="left", validate="one_to_one")
    prev = raw.copy()
    prev.trial += 1
    data = reference.loc[reference.session_type.eq(st)].merge(raw, on=["session_type", *KEY], how="left",
                                                              validate="one_to_one")
    data = data.merge(prev, on=KEY, suffixes=("", "_prev"), how="left", validate="one_to_one")
    data = data.sort_values(KEY, ignore_index=True)
    np.testing.assert_array_equal(data.abort, data.abort_event.eq(3))
    np.testing.assert_array_equal(data.led, data.LED_trial)
    assert (data.abort.eq(1) | data.success.isin([1, -1])).all()
    assert (data.abort_event_prev.eq(3) | data.success_prev.isin([1, -1])).all()
    previous_on = data.LED_trial_prev.eq(1)
    assert (data.LED_trial_prev.eq(0) | (previous_on & data.timed_fix_prev.notna()
            & data.LED_onset_wrt_fix_prev.notna() & data.timed_fix_prev.ne(data.LED_onset_wrt_fix_prev))).all()
    exposed = previous_on & data.timed_fix_prev.gt(data.LED_onset_wrt_fix_prev)
    if st == 7:
        prev_offset = data.timed_fix_prev
    elif st == 8:
        prev_offset = data.LED_onset_wrt_fix_prev + 1.
    else:
        prev_offset = data.LED_onset_wrt_fix_prev + data.LED_duration_prev
        np.testing.assert_allclose(prev_offset[exposed], data.intended_fix_prev[exposed]+1, rtol=0, atol=1e-8)
    last_interval = np.where(data.led.eq(1), np.minimum(data.timed_fix, data.LED_onset_wrt_fix), data.timed_fix)
    gap = (data.trial_start - data.trial_start_prev)*86400 + data.time_to_CNP - data.time_to_CNP_prev
    gap = (gap - prev_offset + last_interval).where(exposed)
    assert np.isfinite(gap[exposed]).all() and gap[exposed].ge(0).all() and data.intended_fix.notna().all()
    frame = data[["session_type", *KEY, "abort", "led", "intended_fix"]].copy()
    frame[["session_type", *KEY]] = frame[["session_type", *KEY]].astype(int)
    frame["previous_reward"] = data.success_prev.eq(1).astype(int)
    frame["previous_abort"] = data.abort_event_prev.eq(3).astype(int)
    frame["previous_LED_experienced"] = exposed.astype(int)
    frame["LED_free_gap_s"] = gap

    # Round-robin across shuffled trials in each outcome x LED cell. Carry the offset
    # between cells so each session and each of its cells are both split as evenly as possible.
    cells = 2*frame.abort + frame.led
    fold = np.zeros(len(frame), dtype=int)
    for (rat, session), group in frame.groupby(["animal", "session"]):
        rng = np.random.default_rng([SEED, st, rat, session])
        order = rng.permutation(np.arange(1, 6))
        offset = 0
        for _, indices in group.groupby(cells.loc[group.index]).groups.items():
            idx = rng.permutation(indices)
            fold[idx] = order[(np.arange(len(idx)) + offset) % 5]
            offset += len(idx)
    assert np.isin(fold, np.arange(1, 6)).all()
    frame["fold"] = fold
    # A previous trial outside the scoring population cannot be a held-out trial.
    lag_index = pd.MultiIndex.from_frame(frame[KEY].assign(trial=frame.trial-1))
    frame["previous_scored_fold"] = frame.set_index(KEY).fold.reindex(lag_index, fill_value=0).to_numpy()
    frame["test_weight"] = np.nan
    for k in range(1, 6):
        test = fold == k
        train = ~test & frame.previous_scored_fold.ne(k)
        abort_ids = frame.index[train & frame.abort.eq(1)]
        valid_ids = frame.index[train & frame.abort.eq(0)]
        rng = np.random.default_rng([SEED, st, k])
        picked = rng.choice(valid_ids, len(abort_ids), replace=False)
        frame[f"subsample_fold_{k}"] = frame.index.isin(np.r_[abort_ids, picked]).astype(int)
        # Match the historical scoring rule separately within each rat and each test fold.
        for rat, rows in frame[test].groupby("animal"):
            cell = cells[rows.index]
            n = np.bincount(cell, minlength=4)
            assert n.min() > 0
            frame.loc[rows.index, "test_weight"] = n.min() / n[cell]
        fold_sizes.append(dict(session_type=st, fold=k, test=int(test.sum()),
                               purged=int((~test & ~train).sum()), training_aborts=len(abort_ids),
                               training_valid=len(valid_ids), subsampled_per_outcome=len(abort_ids)))
    assert frame.test_weight.notna().all()
    frames.append(frame)

# %% Fit the GLMMs and score conditional predictions for held-out trials in known sessions.
frame = pd.concat(frames, ignore_index=True)
frame.index.name = "row"
prediction_cols = ["subsample_baseline", "subsample_with_gap", "weighted_baseline", "weighted_with_gap",
                   "subsample_no_gap_no_intended_fix", "weighted_no_gap_no_intended_fix",
                   "subsample_with_gap_no_intended_fix", "weighted_with_gap_no_intended_fix"]
with TemporaryDirectory(prefix="led7_trial_gap_") as scratch:
    work = Path(scratch)
    frame.to_csv(work / "trial_design.csv", na_rep="NA")
    subprocess.run([os.environ.get("RSCRIPT", "Rscript"), str(HERE / "pooled_trial_led_gap_lme4.R"),
                    str(work)], check=True)
    predictions = pd.concat(pd.read_csv(p) for p in sorted(work.glob("pred_*.csv"))).set_index("row")
    assert predictions.index.is_unique and np.array_equal(np.sort(predictions.index), frame.index)
    frame = frame.join(predictions[prediction_cols], validate="one_to_one")
    estimates = pd.concat([pd.read_csv(p) for p in sorted(work.glob("est_*.csv"))], ignore_index=True)
    offsets = pd.concat([pd.read_csv(p) for p in sorted(work.glob("offset_*.csv"))], ignore_index=True)
assert frame[prediction_cols].apply(lambda s: s.between(0, 1).all()).all()
assert len(estimates) == 5 * len(types) * len(prediction_cols)
assert not estimates.duplicated(["session_type", "fold", "method", "model"]).any()

scores = []
for st, rows in frame.groupby("session_type"):
    record = dict(session_type=st, trials=len(rows), sessions=rows.groupby(["animal", "session"]).ngroups)
    for col in prediction_cols:
        record[col] = roc_auc_score(rows.abort, rows[col], sample_weight=rows.test_weight)
    for method in ["subsample", "weighted"]:
        record[method+"_delta"] = record[method+"_with_gap"] - record[method+"_baseline"]
    scores.append(record)
score_table = pd.DataFrame(scores)
OUT.mkdir(exist_ok=True)
frame.to_csv(OUT / "heldout_trials.csv.gz", index=False)
estimates.to_csv(OUT / "fold_fits.csv", index=False)
offsets.to_csv(OUT / "training_random_intercepts.csv.gz", index=False)
pd.DataFrame(fold_sizes).to_csv(OUT / "fold_counts.csv", index=False)
score_table.to_csv(OUT / "test_auroc.csv", index=False)
print(score_table.to_string(index=False), flush=True)
