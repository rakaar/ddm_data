# %%
"""Add current timing-inferred in-port exposure to the subsampled GLMM."""
import argparse
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# %% Load the exact scored rows, training masks and test weights from the no-gap run.
here = Path(__file__).resolve().parent
root = here.parents[1]
baseline = here / "results/pooled_trial_led_gap_glmm"
out = here / "results/subsampled_current_exposure"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--with-gap", action="store_true", help="Include the previous-trial LED-free gap.")
parser.add_argument("--outcome-factor", action="store_true", help="Treatment-code previous outcome, reference incorrect.")
args = parser.parse_args()
with_gap = args.with_gap
exposure_only = out
if with_gap:
    out = here / "results/subsampled_current_exposure_with_gap"
if args.outcome_factor:
    out = out.with_name(out.name + "_outcome_factor")
keys = ["animal", "session", "trial"]
trials = pd.read_csv(baseline / "heldout_trials.csv.gz")
frames = []
for st, rows in trials.groupby("session_type", sort=False):
    raw = pd.read_csv(root / f"raw_data/LED7_s{st}.csv",
                      usecols=keys + ["timed_fix", "LED_trial", "training_level"],
                      float_precision="round_trip")
    juan = pd.read_csv(root / f"juan_LED7_csvs_sess_type/outLED7_sess_type_{st}.csv",
                       usecols=keys + ["LED_onset"], float_precision="round_trip")
    rows = rows.merge(raw, on=keys, how="left", validate="one_to_one").merge(
        juan.rename(columns={"LED_onset": "LED_onset_wrt_fix"}), on=keys, how="left", validate="one_to_one")
    assert rows.training_level.eq(16).all() and rows.led.eq(rows.LED_trial).all()
    on = rows.led.eq(1)
    assert np.isfinite(rows.loc[on, ["timed_fix", "LED_onset_wrt_fix"]]).all().all()
    rows["current_LED_experienced"] = (on & rows.timed_fix.gt(rows.LED_onset_wrt_fix)).astype(int)
    frames.append(rows)
data = pd.concat(frames, ignore_index=True)
assert data[keys + ["session_type"]].equals(trials[keys + ["session_type"]])
out.mkdir(exist_ok=True)

# %% Fit and score held-out predictions exactly once per trial.
with TemporaryDirectory() as tmp:
    work = Path(tmp)
    data.to_csv(work / "design.csv", index=False)
    subprocess.run([os.environ.get("RSCRIPT", "Rscript"), str(here / "subsampled_current_exposure.R"),
                    str(work), str(out), "with_gap" if with_gap else "no_gap",
                    "factor" if args.outcome_factor else "indicators"], check=True)
    preds = pd.concat(pd.read_csv(p) for p in work.glob("pred_*.csv"))
data = data.merge(preds, on=["session_type", "fold", *keys], how="left", validate="one_to_one")
assert len(preds) == len(data) and data.pred.between(0, 1).all()
scores = []
for st, rows in data.groupby("session_type"):
    weights = rows.groupby(["animal", "fold", "abort", "led"]).test_weight.sum().unstack(["abort", "led"])
    np.testing.assert_allclose(weights, np.broadcast_to(weights.iloc[:, [0]], weights.shape))
    score = dict(session_type=st, trials=len(rows),
                 baseline=roc_auc_score(rows.abort, rows.subsample_baseline, sample_weight=rows.test_weight))
    if with_gap:
        score["with_gap"] = roc_auc_score(rows.abort, rows.subsample_with_gap, sample_weight=rows.test_weight)
    score["with_gap_and_current_exposure" if with_gap else "with_current_exposure"] = roc_auc_score(
        rows.abort, rows.pred, sample_weight=rows.test_weight)
    scores.append(score)
scores = pd.DataFrame(scores)
np.testing.assert_allclose(scores.baseline, pd.read_csv(baseline / "test_auroc.csv").subsample_baseline)
if with_gap:
    prior = pd.read_csv(exposure_only / "test_auroc.csv")
    scores = scores.merge(prior[["session_type", "trials", "with_current_exposure"]],
                          on=["session_type", "trials"], validate="one_to_one", how="left")
    assert scores.with_current_exposure.notna().all()
    scores = scores[["session_type", "trials", "baseline", "with_gap", "with_current_exposure",
                     "with_gap_and_current_exposure"]]
scores.to_csv(out / "test_auroc.csv", index=False)
data[["session_type", *keys, "fold", "abort", "led", "current_LED_experienced", "test_weight",
      "subsample_baseline", "pred"]].to_csv(out / "predictions.csv.gz", index=False)
print(scores.to_string(index=False))
