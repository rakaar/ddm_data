"""Fixation-entry covariates, built chronologically on each original LED7 trial stream."""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.signal import lfilter


HERE = Path(__file__).resolve().parent
FITS = HERE.parent
RESULTS = HERE / "results"
RATS = (92, 98)
TYPES = (7, 8, 9)


def past_average(value, observed, half_life, lag=1, prior=0.2, strength=4.):
    """Exponentially weighted mean. Empty/gap trials advance time; earliest contribution is at t-lag."""
    observed = pd.Series(observed, index=value.index).fillna(False) & value.notna()
    decay = 0.5 ** (1 / half_life)
    impulse = np.column_stack([value.where(observed, 0.), observed.astype(float)])
    totals = lfilter([1.], [1., -decay], impulse, axis=0)
    mean = (prior * strength + totals[:, 0]) / (strength + totals[:, 1])
    return pd.Series(mean, index=value.index).shift(lag, fill_value=prior)


def entry_features(recording, session_type):
    """Only current assignment, entry latency, trial index and start clock can enter unlagged."""
    r = recording.set_index("trial", verify_integrity=True).sort_index()
    ix = np.arange(int(r.index.min()), int(r.index.max()) + 1)
    r = r.reindex(ix)
    f = {}
    abort = r.abort_event.eq(3)
    valid = r.success.isin([-1, 1])
    known = abort | valid
    correct = r.success.eq(1)
    incorrect = r.success.eq(-1)
    event = abort.astype(float)
    on = r.LED_trial.eq(1)
    exposed = on & r.timed_fix.gt(r.LED_onset_time)
    exposure = (r.timed_fix - r.LED_onset_time).clip(lower=0)
    if session_type in (8, 9):
        exposure = exposure.clip(upper=1.)
    post = r.timed_fix - r.intended_fix
    entry = np.log1p(r.time_to_CNP)
    minutes = (r.trial_start - r.trial_start.iloc[0]) * 1440

    # Current observations at fixation entry.
    f["progress"] = (ix - ix[0]) / 100.
    f["led"] = r.LED_trial
    f["entry"] = entry
    for sec, name in [(0.25, "entry_250ms"), (2., "entry_2s"), (.015, "entry_15ms"),
                      (.10, "entry_100ms"), (.7, "entry_700ms"), (5., "entry_5s")]:
        f[name] = (entry - np.log1p(sec)).clip(lower=0.)
    f["elapsed"] = np.log1p(minutes.clip(lower=0))
    f["late_45min"] = (minutes - 45.).clip(lower=0) / 60
    f["first_40_trials"] = np.maximum(0, 40 - (ix - ix[0])) / 40.
    f["led_x_entry"] = on * entry
    f["led_x_entry_250ms"] = on * f["entry_250ms"]
    f["led_x_entry_2s"] = on * f["entry_2s"]
    # Exact predecessors and the archived additive model.
    f["prev_abort"] = abort.shift(1).astype(float)
    f["prev_incorrect"] = incorrect.shift(1).astype(float)
    f["prev_light"] = exposed.shift(1).astype(float)
    f["prev_hold"] = r.timed_fix.shift(1)
    f["prev_ild"] = (r.ILD.abs() - 4.).where(valid, 0.).shift(1)
    f["prev_abl"] = (r.ABL - 40.).where(valid, 0.).shift(1)
    f["older_abort"] = (abort.shift(2, fill_value=False) | abort.shift(3, fill_value=False)).astype(float)
    f["abort_rate_t4"] = past_average(event, known, 5, lag=4, prior=.5, strength=1.)
    f["prev_light_duration"] = exposure.where(on, 0.).shift(1)
    f["post_correct"] = post.where(correct, 0.).shift(1)
    f["post_incorrect"] = post.where(incorrect, 0.).shift(1)
    lit_abort = abort & exposed
    f["older_lit_abort"] = (lit_abort.shift(2, fill_value=False) | lit_abort.shift(3, fill_value=False)).astype(float)

    # Fast and slow local history, including an estimate of this session's base rate.
    for h in [2, 12, 48, 150]:
        f[f"rate_{h}"] = past_average(event, known, h)
    f["session_rate"] = (event.cumsum().shift(fill_value=0) + 2.) / (known.cumsum().shift(fill_value=0) + 10.)
    f["rate_change"] = f["rate_2"] - f["rate_48"]
    for lag in (2, 3, 4, 5):
        f[f"abort_t{lag}"] = abort.shift(lag, fill_value=False).astype(float)
    index = pd.Series(ix, index=ix)
    for name, was in [("abort", abort), ("correct", correct)]:
        last_id = index.where(was).shift().ffill()
        f[f"trials_since_{name}"] = np.log1p((index - last_id).fillna(index - ix[0]).clip(upper=120))
        # The anchor is the end of a completed trial. The current clock is the trial start.
        last_end = r.trial_end.where(was).shift().ffill()
        seconds = (r.trial_start - last_end.fillna(r.trial_start.iloc[0])) * 86400
        f[f"time_since_{name}"] = np.log1p(seconds.clip(0, 1800))
    f["consecutive_aborts"] = abort.astype(int).groupby((~abort).cumsum()).cumsum().shift(fill_value=0).clip(upper=8)
    f["abort_x_entry"] = f["prev_abort"] * entry
    f["error_x_entry"] = f["prev_incorrect"] * entry
    f["abort_x_fast_entry"] = f["prev_abort"] * f["entry_250ms"]
    f["error_x_fast_entry"] = f["prev_incorrect"] * f["entry_250ms"]
    f["rate_x_entry"] = f["rate_12"] * entry

    # Past movement/response timing, estimated vigor and rewarded-choice history.
    f["prev_entry"] = entry.shift()
    f["typical_entry"] = past_average(entry, entry.notna(), 12, prior=np.log(2.))
    f["relative_entry"] = entry - f["typical_entry"]
    f["abs_entry_change"] = (entry - f["prev_entry"]).abs()
    f["entry_deviation"] = f["relative_entry"].abs()
    f["typical_hold"] = past_average(np.log1p(r.timed_fix.clip(0, 5)), known, 12, prior=.5)
    f["typical_rt"] = past_average(post.clip(0, 1), valid & post.between(0, 1), 12, prior=.25)
    move = r.timed_MT.clip(0, 5)
    f["prev_move"] = np.log1p(move.where(valid, 0.)).shift()
    f["typical_move"] = past_average(np.log1p(move), valid, 12, prior=.45)
    f["prev_trial_duration"] = np.log1p(r.trial_duration.clip(0, 120)).shift()
    f["prev_hold_log"] = np.log1p(f["prev_hold"])
    f["rewarded_fraction"] = past_average(correct.astype(float), known, 20, prior=.6)
    f["other_event_rate"] = past_average((~known).astype(float), r.trial_start.notna(), 12, prior=.05)
    f["previous_side3"] = (valid & r.response_poke.eq(3)).shift().astype(float)
    f["previous_signed_ild"] = r.ILD.where(valid, 0.).shift(1)
    f["previous_heard_wait"] = r.intended_fix.where(valid, 0.).shift(1)
    f["typical_heard_wait"] = past_average(r.intended_fix.clip(0, 4), valid, 12, prior=.8)
    f["typical_aborted_wait"] = past_average(r.timed_fix.clip(0, 4), abort, 12, prior=.6)
    f["prev_wait_departure"] = f["previous_heard_wait"] - f["typical_heard_wait"]

    # Same-LED persistence and changes after a lit abort versus ordinary aborts.
    last_assignment = r.LED_trial.shift()
    f["same_led"] = r.LED_trial.eq(last_assignment).astype(float)
    f["same_led_prev_abort"] = f["same_led"] * f["prev_abort"]
    f["current_led_prev_light"] = on * f["prev_light"]
    f["current_led_prev_abort"] = on * f["prev_abort"]
    f["repeat_lit_abort"] = on * f["older_lit_abort"]
    for h in (8, 48):
        recent_on = past_average(event, known & on, h)
        recent_off = past_average(event, known & r.LED_trial.eq(0), h)
        f[f"same_led_rate_{h}"] = recent_on.where(on, recent_off)
        f[f"opposite_led_rate_{h}"] = recent_off.where(on, recent_on)
    f["recent_exposure"] = past_average(exposed.astype(float), known, 12, prior=.2)
    f["recent_lit_abort"] = past_average(lit_abort.astype(float), known, 12, prior=.08)
    f["exposure_x_gap"] = f["prev_light"] * f["time_since_abort"]

    # A rank relative to this rat's own already observed entries. Only entry is used on trial t.
    for length in (20, 100):
        f[f"entry_rank_{length}"] = entry.rolling(length+1, min_periods=1).rank(method="average", pct=True)
    entry_second = past_average(entry**2, entry.notna(), 12, prior=np.log(2.)**2)
    f["entry_sd"] = np.sqrt((entry_second - f["typical_entry"]**2).clip(lower=0.))
    f["rewarded_recently"] = past_average(correct.astype(float), known, 4, prior=.6)
    f["very_fast_recently"] = past_average(r.time_to_CNP.lt(.1).astype(float), entry.notna(), 20)
    for name, outcome in [("abort", abort), ("correct", correct), ("incorrect", incorrect)]:
        after_outcome = outcome.shift(fill_value=False)
        usual = past_average(entry, after_outcome, 40, prior=np.log(2.))
        f[f"entry_vs_after_{name}"] = (entry-usual).where(after_outcome, 0.)

    # Estimate abort incidence per second of *experienced pre-sound* waiting on earlier trials.
    # A choice ends the at-risk interval at sound; an abort ends it at port exit.
    stop = r.timed_fix.where(abort, r.intended_fix.where(valid))
    for lo, hi, label in [(0., .30, "early"), (.30, .70, "middle"), (.70, 2., "late")]:
        exposure_time = (stop-lo).clip(lower=0., upper=hi-lo).fillna(0.)
        event_in = abort & stop.ge(lo) & stop.lt(hi)
        sound_in = valid & stop.ge(lo) & stop.lt(hi)
        for h in (8, 50):
            totals = lfilter([1.], [1., -(0.5**(1/h))],
                             np.column_stack([event_in, sound_in, exposure_time]), axis=0)
            for col, what, rate0 in [(0,"abort",.3), (1,"sound",1.)]:
                rate = (totals[:, col] + rate0) / (totals[:,2]+1.)
                f[f"{what}_hazard_{label}_{h}"] = pd.Series(np.log(rate), index=ix).shift(1, fill_value=np.log(rate0))

    # Online state matching: abort rate on past trials with a similar pre-entry context.
    for h in (16, 80):
        bands = pd.cut(r.time_to_CNP, [-np.inf,.10,.6,2.,np.inf], labels=False)
        similar = pd.Series(.2,index=ix)
        for band in range(4):
            use_band = bands.eq(band)
            rate = past_average(event, known & use_band, h)
            similar = similar.where(~use_band, rate)
        f[f"similar_entry_rate_{h}"] = similar

    last_lit_start = r.trial_start.where(exposed).shift().ffill()
    f["no_lit_yet"] = last_lit_start.isna().astype(float)
    gap_lit = (r.trial_start - last_lit_start.fillna(r.trial_start.iloc[0])) * 86400
    f["since_lit_start"] = np.log1p(gap_lit.clip(0, 3600))
    # Past in-port exposure, discounted in wall-clock seconds. The weight uses start-to-start
    # time; the nominal part of a fixed pulse after exit is a protocol proxy.
    lit_amount = exposure.where(exposed, 0.).fillna(0.).to_numpy()
    remaining = ((1.-exposure).clip(0, 1).where(exposed, 0.).fillna(0.).to_numpy()
                 if session_type in (8,9) else np.zeros(len(ix)))
    start_seconds = (minutes*60).to_numpy()
    for tau in (20, 120):
        accum = np.zeros(2)
        previous_start = start_seconds[0]
        history = np.zeros((len(ix),2))
        for j, now in enumerate(start_seconds):
            if np.isnan(now):
                continue
            accum *= .5**(max(0., now-previous_start)/tau)
            history[j] = accum
            accum += [lit_amount[j], remaining[j]]
            previous_start = now
        f[f"light_seconds_{tau}"] = np.log1p(history[:,0])
        f[f"nominal_tail_{tau}"] = np.log1p(history[:,1])

    rem = (r.trial_duration - r.time_to_CNP - r.timed_fix - move.where(valid,0.)).clip(0, 120)
    for category, observed in [("reward",correct),("error",incorrect),("abort",abort)]:
        v = np.log1p(rem.where(observed,0.)).fillna(0.)
        f["prev_remainder_"+category] = v.shift()
        f["typical_remainder_"+category] = past_average(v,observed & rem.notna(),20,prior=1.)

    # Two-state filters. A high/low abort propensity has finite persistence. Use the prior
    # for trial t as its predictor; update its posterior only after observing trial t.
    for persist in (8, 40):
        prior_high = .35
        prior_history = np.empty(len(ix))
        for j, (is_known, is_abort) in enumerate(zip(known, abort)):
            prior_history[j] = prior_high
            if is_known:
                lhi, llo = (.42, .10) if is_abort else (.58,.90)
                prior_high = prior_high*lhi / (prior_high*lhi+(1-prior_high)*llo)
            prior_high = .35 + (prior_high-.35)*(1-1/persist)
        f[f"state_prior_{persist}"] = prior_history

    # A distant-history comparator keeps slow session state while withholding the last 20 trials.
    starts = {"typical_hold":.5, "typical_rt":.25, "typical_entry":np.log(2.), "typical_move":.45,
              "rewarded_fraction":.6, "rate_48":.2}
    for n, start in starts.items():
        f["distant_"+n] = f[n].shift(20, fill_value=start)

    # Clock gap from the last recorded trial end to this trial start. Both timestamps
    # are already known by fixation entry; skip gaps in trial IDs for this step.
    gap = ((r.trial_start-r.trial_end.shift())*86400).clip(0., 180.)
    f["gap_missing"] = gap.isna().astype(float)
    f["gap"] = np.log1p(gap.fillna(0.))
    f["gap_over_3s"] = (f["gap"]-np.log(4.)).clip(lower=0.)
    f["gap_over_10s"] = (f["gap"]-np.log(11.)).clip(lower=0.)
    lateral = np.log1p(r.timed_LNP.clip(0., 30.))
    for label, was in [("correct", correct), ("incorrect", incorrect)]:
        f["prev_lateral_"+label] = lateral.where(was, 0.).fillna(0.).shift()
        f["recent_lateral_"+label] = past_average(lateral, was, 16, prior=.2)
    f["prev_lateral_missing"] = (valid & lateral.isna()).shift(fill_value=False).astype(float)
    left = r.LED_powerL.gt(0)
    right = r.LED_powerR.gt(0)
    # Only previously experienced light enters these side-specific features.
    for name, side in [("left", left & ~right), ("right", right & ~left), ("bilateral", left & right)]:
        was_lit = exposed & side
        f["prev_lit_"+name] = was_lit.shift(fill_value=False).astype(float)
        f["recent_lit_"+name] = past_average(was_lit.astype(float), known, 20, prior=0.)
    for n in ["rate_48","typical_move","typical_hold","typical_rt","rewarded_fraction","entry_rank_20"]:
        f["current_led_x_"+n] = on*f[n]
    return pd.DataFrame(f, index=ix).rename_axis("trial")


def load_cells():
    """Match original grouped test keys, splits and entry-time predictors in the saved experiment."""
    archive = pd.read_csv(FITS / "led7_additive_entry_latency_shape/heldout_scores.csv.gz",
                          float_precision="round_trip")
    previous = pd.read_csv(FITS / "led7_abort_valid_previous_sound_comparison/heldout_predictions.csv.gz",
                           usecols=["animal", "session_type", "scheme", "session", "trial", "progress_100",
                                    "previous_outcome", "previous_in_port_light"])
    cells = {}
    audit = []
    for st in TYPES:
        source = FITS.parent / f"raw_data/LED7_s{st}.csv"
        source_hash = hashlib.sha256(source.read_bytes()).hexdigest()
        raw = pd.read_csv(source, float_precision="round_trip")
        for rat in RATS:
            raw_rat = raw[raw.animal.eq(rat)].copy()
            config = json.loads((FITS / f"led7_{rat}_s{st}_abort_valid_history_glm_three_outcomes_prev_timed_fix" /
                                 "run_summary.json").read_text())
            assert config["source_sha256"] == source_hash
            archived = archive.query("animal == @rat and session_type == @st")
            ref = archived[archived.scheme.eq("grouped")].set_index(["session", "trial"]).sort_index()
            prev = previous.query("animal == @rat and session_type == @st and scheme == 'grouped'").set_index(
                ["session", "trial"]).loc[ref.index]
            frames = []
            for session, group in raw_rat.groupby("session", sort=True):
                if session not in ref.index.get_level_values("session"):
                    continue
                built = entry_features(group, st)
                # At one genuine prediction per session, remove all later trials and mask the present
                # trial's outcome, delivered stimulus, port exit, RT and other post-entry information.
                ids = ref.xs(session).index
                probe = ids[len(ids)//2]
                prefix = group.loc[group.trial.le(probe)].copy()
                allowed = ["trial", "trial_start", "LED_trial", "time_to_CNP"]
                prefix.loc[prefix.trial.eq(probe), prefix.columns.difference(allowed)] = np.nan
                pd.testing.assert_series_equal(built.loc[probe], entry_features(prefix, st).loc[probe])
                selected = built.loc[ids].copy()
                selected["session"] = session
                frames.append(selected.reset_index().set_index(["session", "trial"]))
            features = pd.concat(frames).loc[ref.index]
            assert np.array_equal(ref.abort, raw_rat.set_index(["session", "trial"]).loc[ref.index].abort_event.eq(3))
            for column, saved in [("led", ref.current_led), ("older_abort", ref.older_abort),
                                  ("progress", prev.progress_100), ("prev_light", prev.previous_in_port_light),
                                  ("prev_abort", prev.previous_outcome.eq("abort")),
                                  ("prev_incorrect", prev.previous_outcome.eq("incorrect"))]:
                np.testing.assert_allclose(features[column], saved)
            # Rare missing previous optional movement times: zero plus an explicit missing indicator.
            for col in ["prev_move", "prev_trial_duration", "prev_entry", "abs_entry_change"]:
                features[col+"_missing"] = features[col].isna().astype(int)
                features[col] = features[col].fillna(0.)
            assert np.isfinite(features).all().all(), features.columns[~np.isfinite(features).all()].tolist()
            sess = ref.index.get_level_values("session").to_numpy(int)
            splits = {}
            for sp in config["folds"]:
                tr = np.flatnonzero(np.isin(sess, sp["training_sessions"]))
                te = np.flatnonzero(np.isin(sess, sp["test_sessions"]))
                saved = archived.loc[archived.scheme.eq(sp["scheme"]) & archived.fold.eq(sp["fold"])]
                saved = saved.set_index(["session", "trial"]).sort_index()
                assert ref.index[te].equals(saved.index) and set(sess[tr]).isdisjoint(sess[te])
                splits[sp["scheme"], sp["fold"]] = (tr, te)
            truth = raw_rat.set_index(["session","trial"]).loc[ref.index]
            stop_time = truth.timed_fix.where(ref.abort.eq(1), truth.intended_fix).to_numpy()
            assert np.all(stop_time[np.isfinite(stop_time)] > 0)
            # Separate supervised target: never part of the design and only accessed for training rows.
            cells[rat, st] = (features, ref, splits, archived, stop_time)
            audit.append(dict(animal=rat, session_type=st, trials=len(ref), sessions=len(np.unique(sess)),
                              aborts=ref.abort.sum(), prefix_probes=len(frames), sha256=source_hash))
    assert sum(len(v[1]) for v in cells.values()) == 78349
    return cells, pd.DataFrame(audit)
