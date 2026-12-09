# %%
"""Compare two fixation-clock cutoffs on identical trials within one session type using the published type-8 model specifications."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import subprocess

import numpy as np
import pandas as pd

from incident_auc import incident_auc

# %% Parameters and matched trial population
here = Path(__file__).resolve().parent
repo = here.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--split-led-onset", action="store_true",
                    help="Compare pooled vs split LED weights at a fixed 0.600 s abort cutoff, with intended_fix")
parser.add_argument("--shared-led-weights", action="store_true",
                    help="Fit only the onset-split model with LED effects shared across abort periods")
parser.add_argument("--all-shared-weights", action="store_true",
                    help="Share all slopes across abort periods and fit two period-specific intercepts")
parser.add_argument("--single-intercept", action="store_true",
                    help="Share all slopes and the fixed intercept across abort periods")
parser.add_argument("--session-type", type=int, choices=(7, 8, 9), default=7)
parser.add_argument("--two-intercepts-no-fix", action="store_true",
                    help="Fit shared slopes and two intercepts without intended_fix as a predictor")
parser.add_argument("--led-history-interactions", action="store_true",
                    help="Add six shared LED by previous-trial interactions to the two-intercept model without intended_fix")
parser.add_argument("--interaction-fix-intercepts", action="store_true",
                    help="Compare one and two intercepts with intended_fix and all six LED/history interactions")
gaps = parser.add_mutually_exclusive_group()
gaps.add_argument("--led-gap", action="store_true",
                    help="Add one gap per trial, to scheduled onset on ON trials or a training median on OFF trials")
gaps.add_argument("--completed-gap", action="store_true",
                  help="Use the historical completed gap through current LED onset or center exit (retrospective)")
args = parser.parse_args()
if (args.led_gap or args.completed_gap) and not args.interaction_fix_intercepts:
    parser.error("Gap comparisons require --interaction-fix-intercepts")
no_fix = args.two_intercepts_no_fix or args.led_history_interactions
no_fix_model = "led_history_interactions" if args.led_history_interactions else "two_intercepts_no_fix"
if no_fix and args.single_intercept:
    parser.error("Choose either one or two intercepts")
session_type = args.session_type
all_shared = args.all_shared_weights or args.single_intercept or no_fix
shared_led = args.shared_led_weights
split_led = args.interaction_fix_intercepts or all_shared or shared_led or args.split_led_onset
onset_cut = 0.288
out = here / "results" / (f"s{session_type}_split_led_onset" if split_led else f"s{session_type}_two_bin_cutoffs")
if shared_led:
    out = here / f"results/s{session_type}_shared_led_weights"
if all_shared:
    out = here / "results" / (f"s{session_type}_single_intercept" if args.single_intercept else f"s{session_type}_all_shared_weights")
if no_fix:
    out = here / "results" / f"s{session_type}_{no_fix_model}"
if args.interaction_fix_intercepts:
    out = here / "results" / f"s{session_type}_interaction_fix_intercepts"
    if args.led_gap:
        out = out.with_name(out.name + "_gap")
    elif args.completed_gap:
        out = out.with_name(out.name + "_completed_gap")
out.mkdir(exist_ok=True)
cutoffs = (0.600,) if split_led else (0.288, 0.600)
models = ["separate_fix", "split_onset_fix"] if split_led else ["separate_history", "shared_fix", "separate_fix"]
if shared_led:
    models = ["shared_onset_fix"]
if all_shared:
    models = ["single_intercept" if args.single_intercept else "all_shared_fix"]
if no_fix:
    models = [no_fix_model]
if args.interaction_fix_intercepts:
    models = ["one_fix_interactions", "two_fix_interactions"]
key = ["animal", "session", "trial"]
d = pd.read_csv(here / "results/pooled_trial_led_gap_glmm/heldout_trials.csv.gz").query("session_type == @session_type")
raw_path = repo / f"raw_data/LED7_s{session_type}.csv"
raw = pd.read_csv(raw_path, usecols=key + ["timed_fix", "LED_trial", "abort_event"])
if args.led_gap:
    timing = pd.read_csv(raw_path, usecols=key + ["trial_start", "time_to_CNP", "LED_duration"],
                         float_precision="round_trip")
    raw = raw.merge(timing, on=key, validate="one_to_one")
juan = pd.read_csv(repo / f"juan_LED7_csvs_sess_type/outLED7_sess_type_{session_type}.csv",
                   usecols=key + ["LED_onset", "training_level"]).rename(columns={"LED_onset": "LED_onset_wrt_fix"})
d = d.merge(raw, on=key, how="left", validate="one_to_one").merge(juan, on=key, how="left", validate="one_to_one")
d = d.rename(columns={"previous_reward": "previous_correct", "previous_LED_experienced": "previous_light"})
assert d.training_level.eq(16).all() and d.led.eq(d.LED_trial).all() and d.abort.eq(d.abort_event.eq(3)).all()
# An abort with no timestamp has no measurable risk duration. History and folds were assigned upstream.
missing_abort_time = d.abort.eq(1) & d.timed_fix.isna()
if missing_abort_time.any():
    print("Omitting aborts with missing timed_fix:")
    print(d.loc[missing_abort_time, key + ["fold"]].to_string(index=False))
    d = d.loc[~missing_abort_time].copy()
end = np.where(d.abort == 1, d.timed_fix, d.intended_fix)
onset = np.where(d.led == 1, d.LED_onset_wrt_fix, np.inf)
assert np.all((0 < end) & (end <= d.intended_fix)) and np.isfinite(onset[d.led == 1]).all()
assert not np.any((d.abort == 1) & ((end == onset) | np.isin(end, cutoffs)))
features = key + ["fold", "previous_scored_fold", "previous_correct", "previous_abort", "previous_light", "intended_fix"]
if args.completed_gap:
    # Match the original trial GLMM exactly, using the same paired-trial column.
    np.testing.assert_array_equal(d.LED_free_gap_s.notna(), d.previous_light.eq(1))
    d["gap_s"] = d.LED_free_gap_s.where(d.previous_light.eq(1), 0)
    assert np.isfinite(d.gap_s).all() and d.gap_s.ge(0).all()
    features += ["gap_s"]
    d.groupby(["previous_light", "led"]).gap_s.agg(["size", "min", "median", "max"]).to_csv(out / "gap_by_assignment.csv")
if args.led_gap:
    # Use the immediate previous trial in the original timeline of the same session.
    prev = raw.merge(juan[key + ["LED_onset_wrt_fix"]], on=key, how="left", validate="one_to_one")
    if session_type == 7:
        prev["prev_offset"] = prev.timed_fix
    elif session_type == 8:
        prev["prev_offset"] = prev.LED_onset_wrt_fix + 1
    else:
        prev["prev_offset"] = prev.LED_onset_wrt_fix + prev.LED_duration
    prev.trial += 1
    d = d.merge(prev[key + ["trial_start", "time_to_CNP", "prev_offset"]], on=key,
                how="left", suffixes=("", "_prev"), validate="one_to_one")
    exposed = d.previous_light.eq(1)
    d["gap_entry_s"] = ((d.trial_start - d.trial_start_prev) * 86400 + d.time_to_CNP
                        - d.time_to_CNP_prev - d.prev_offset).where(exposed, 0)
    assert np.isfinite(d.gap_entry_s).all() and d.gap_entry_s.ge(0).all()
    # Check the clock against the previous analysis. Its completed endpoint is never used in fitting.
    last_observed = np.minimum(onset, d.timed_fix)
    np.testing.assert_allclose((d.gap_entry_s + last_observed)[exposed], d.LED_free_gap_s[exposed], atol=1e-7)
    features += ["led", "gap_entry_s", "LED_onset_wrt_fix", "timed_fix"]
    # Preserve the row index alignment used below after the join.
    end = np.where(d.abort == 1, d.timed_fix, d.intended_fix)
summary, folds, risk_rows = [], [], []
for cut in cutoffs:
    # %% Split time at the cutoff and each trial's own LED onset. Stop at abort or sound.
    parts = []
    for late, (lo, hi) in enumerate([(0, cut), (cut, np.inf)]):
        for light in (0, 1):
            start = np.maximum(lo, onset) if light else np.full(len(d), lo)
            stop = np.minimum(end, hi) if light else np.minimum(np.minimum(end, hi), onset)
            keep = start < stop
            rows = d.loc[keep, features].copy()
            rows["start"], rows["stop"] = start[keep], stop[keep]
            rows["seconds"] = rows.stop - rows.start
            rows["late"], rows["light"] = late, light
            if split_led:
                rows["early_onset_light"] = light * (onset[keep] < onset_cut)
                rows["late_onset_light"] = light * (onset[keep] >= onset_cut)
            rows["event"] = (d.abort[keep].eq(1) & (rows.stop == end[keep])).astype(int)
            parts.append(rows)
    intervals = pd.concat(parts, ignore_index=True).rename_axis("id").reset_index()
    totals = intervals.groupby(key)[["event", "seconds"]].sum().reindex(pd.MultiIndex.from_frame(d[key]))
    np.testing.assert_array_equal(totals.event, d.abort)
    np.testing.assert_allclose(totals.seconds, end)
    risk_cells = ["late", "light"]
    if split_led:
        assert (intervals.early_onset_light + intervals.late_onset_light == intervals.light).all()
        risk_cells += ["early_onset_light", "late_onset_light"]
    risk_rows.append(intervals.groupby(risk_cells, as_index=False).agg(
        events=("event", "sum"), seconds=("seconds", "sum")).assign(cutoff=cut))

    # %% Exact same R fitting code, trial folds, predecessor exclusion and full-data weights as type 8.
    script = str(here / "compare_s8_two_bin_pamm.R")
    cmd = ([os.environ["LED7_R_EXEC"], "--file=" + script, "--args"]
           if os.environ.get("LED7_R_EXEC") else ["Rscript", script])
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        intervals.to_csv(work / "intervals.csv", index=False)
        fit_args = [str(work / "intervals.csv"), tmp]
        if split_led:
            fit_args.append("split_led_onset")
        if shared_led:
            fit_args.append("shared_led_weights")
        if all_shared:
            fit_args.append("all_shared_weights")
        if args.single_intercept:
            fit_args.append("single_intercept")
        if no_fix:
            fit_args.append("two_intercepts_no_fix")
        if args.led_history_interactions:
            fit_args.append("led_history_interactions")
        if args.interaction_fix_intercepts:
            fit_args.append("interaction_fix_intercepts")
        if args.led_gap:
            fit_args.append("led_gap")
        elif args.completed_gap:
            fit_args.append("completed_gap")
        subprocess.run(cmd + fit_args, check=True)
        if args.led_gap:
            medians = pd.concat(pd.read_csv(work / f"gap_median_{k}.csv") for k in range(6))
            for r in medians.itertuples():
                eligible = d.led.eq(0)
                if r.fold:
                    eligible &= d.fold.ne(r.fold) & d.previous_scored_fold.ne(r.fold)
                x = d.loc[eligible, "timed_fix"].dropna()
                assert r.off_trials == len(x)
                np.testing.assert_allclose(r.median_off_fix_s, x.median())
            medians.to_csv(out / "off_fix_medians.csv", index=False)
        predictions = pd.concat(pd.read_csv(work / f"fold_{k}.csv").assign(fold=k) for k in range(1, 6))
        assert len(predictions) == len(intervals)
        paired = intervals.merge(predictions, on=["id", "fold"], how="left", validate="one_to_one")
        coefs = pd.concat(pd.read_csv(work / f"{m}_betas.csv").assign(model=m) for m in models)
    coefs.to_csv(out / f"coefficients_{cut:.3f}.csv", index=False)
    for m in models:
        assert np.isfinite(paired[m]).all() and (paired[m] > 0).all()
        auc = np.full(len(paired), np.nan)
        for k, g in paired.groupby("fold"):
            _, ranks = np.unique(np.log(g[m]).round(10), return_inverse=True)
            auc[g.index] = incident_auc(g.start.to_numpy(), g.stop.to_numpy(), ranks + 1, g.event.to_numpy())
            folds.append(dict(cutoff=cut, model=m, fold=k, events=int(g.event.sum()), scored_events=int(np.isfinite(auc[g.index]).sum()), auc=np.nanmean(auc[g.index])))
            # A terminal event has no ranking if its fold contains no simultaneous control.
            for t in g.loc[g.event.eq(1) & ~np.isfinite(auc[g.index]), "stop"].unique():
                at_risk = g.start.lt(t) & g.stop.ge(t)
                tied_events = g.event.eq(1) & g.stop.eq(t)
                assert not (at_risk & ~tied_events).any()
            assert np.isnan(auc[g.index[g.event == 0]]).all()
        row = dict(cutoff=cut, model=m, trials=len(d), aborts=int(d.abort.sum()), scored_events=int(np.isfinite(auc).sum()), auroc=np.nanmean(auc))
        led_terms = ["early_onset_light", "late_onset_light"] if "early_onset_light" in set(coefs.loc[coefs.model == m, "term"]) else ["light"]
        for term in led_terms:
            led = coefs.loc[(coefs.model == m) & (coefs.term == term)].set_index("period")
            prefix = "" if term == "light" else term + "_"
            for phase in ["early", "late"]:
                for quantity in ["beta", "lower", "upper"]:
                    row[f"{prefix}{phase}_{quantity}"] = led.loc[phase, quantity]
        summary.append(row)

pd.DataFrame(folds).to_csv(out / "fold_auroc.csv", index=False)
pd.concat(risk_rows).to_csv(out / "risk_counts.csv", index=False)
pd.DataFrame(summary).to_csv(out / "comparison.csv", index=False)
print(pd.DataFrame(summary).to_string(index=False))
