# %%
"""Fit the nominal LED assignment variant of the treatment-coded gap model."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import subprocess

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# %% Original analysis design, including saved per-fold train masks and test weights.
here = Path(__file__).resolve().parent
results = here / "results"
out = results / "subsampled_led_assignment_with_gap_outcome_factor"
parser = argparse.ArgumentParser(description=__doc__)
spec = parser.add_mutually_exclusive_group()
spec.add_argument("--no-current-led", action="store_true", help="Drop the current-trial LED predictor.")
spec.add_argument("--interactions", choices=["history", "history_and_gap"], help="Interact assigned LED with trial history.")
args = parser.parse_args()
mode = args.interactions or "assignment"
if args.no_current_led:
    mode = "no_current_led"
    out = results / "subsampled_no_current_led_with_gap_outcome_factor"
elif args.interactions:
    out = out.with_name(out.name + "_" + mode)
out.mkdir(exist_ok=True)
data = pd.read_csv(results / "pooled_trial_led_gap_glmm/heldout_trials.csv.gz")
keys = ["session_type", "animal", "session", "trial", "fold"]
previous = pd.read_csv(results / "subsampled_current_exposure_with_gap_outcome_factor/predictions.csv.gz",
                       usecols=keys + ["abort", "led", "test_weight"])
pd.testing.assert_frame_equal(data[previous.columns], previous)
raw = pd.concat(pd.read_csv(here.parents[1] / f"raw_data/LED7_s{s}.csv",
                            usecols=keys[:4] + ["LED_trial"]) for s in (7, 8, 9))
data = data.merge(raw, on=keys[:4], how="left", validate="one_to_one")
assert data.LED_trial.eq(data.led).all()

# %% Refit all folds and the balanced full-data coefficient models using identical seeds.
with TemporaryDirectory() as scratch:
    work = Path(scratch)
    data.to_csv(work / "design.csv", index=False)
    subprocess.run([os.environ.get("RSCRIPT", "Rscript"), str(here / "subsampled_current_exposure.R"),
                    scratch, str(out), "with_gap", "factor", mode], check=True)
    preds = pd.concat(pd.read_csv(p) for p in work.glob("pred_*.csv"))
heldout = data[keys + ["LED_trial", "abort", "test_weight"]].merge(preds, on=keys, validate="one_to_one")
assert len(heldout) == len(data) and heldout.pred.between(0, 1).all()
scores = []
for st, rows in heldout.groupby("session_type"):
    scores.append(dict(session_type=st, trials=len(rows), test_auroc=roc_auc_score(
        rows.abort, rows.pred, sample_weight=rows.test_weight)))
heldout.to_csv(out / "predictions.csv.gz", index=False)
pd.DataFrame(scores).to_csv(out / "test_auroc.csv", index=False)
print(pd.DataFrame(scores).to_string(index=False))
