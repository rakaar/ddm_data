"""Paired held-out comparisons for the LED7 previous-trial GLMs."""

import json
import os
from pathlib import Path

import numpy as np
import pandas as pd


# %% Parameters
ANIMALS = (92, 98)
SESSION_TYPES = (7, 8, 9)
N_RESAMPLES = 20_000
SEED = 98
HERE = Path(__file__).resolve().parent
COMPARE_TIMED_FIX = os.environ.get("LED7_PREV_TIMED_FIX", "0") == "1"
old_label, new_label = ("three", "three_plus_timed_fix") if COMPARE_TIMED_FIX else ("binary", "three")
OUTPUT = HERE / ("led7_abort_valid_previous_timed_fix_comparison" if COMPARE_TIMED_FIX
                 else "led7_abort_valid_previous_outcome_comparison")


# %% Pair exactly the same predictions and cluster score differences by session
keys = ["scheme", "fold", "session", "trial"]
common = ["abort", "previous_abort", "previous_in_port_light", "current_led", "progress_100", "training_rate"]
if COMPARE_TIMED_FIX:
    common.append("previous_outcome")
rng = np.random.default_rng(SEED)
comparisons = []
fold_tables = []
duration_breakdown = []
for animal in ANIMALS:
    for session_type in SESSION_TYPES:
        binary_dir = HERE / f"led7_{animal}_s{session_type}_abort_valid_history_glm"
        three_dir = HERE / f"{binary_dir.name}_three_outcomes"
        directories = (three_dir, HERE / f"{three_dir.name}_prev_timed_fix") if COMPARE_TIMED_FIX else (binary_dir, three_dir)
        paired_models = []
        for directory in directories:
            config = json.loads((directory / "run_summary.json").read_text())
            assert config["animal"] == animal and config["session_type"] == session_type
            assert config["full_fit_converged"] and all(fold["converged"] for fold in config["folds"])
            pred = pd.read_csv(directory / "heldout_predictions.csv", float_precision="round_trip")
            pred = pred.set_index(keys, verify_integrity=True).sort_index()
            assert pred.predicted.between(0, 1, inclusive="neither").all()
            paired_models.append((pred, config))
        (old, old_config), (new, new_config) = paired_models
        assert old_config["source_sha256"] == new_config["source_sha256"]
        assert old_config["folds"] == new_config["folds"]
        if COMPARE_TIMED_FIX:
            assert new_config["formula"] == old_config["formula"] + " + previous_timed_fix_s"
        pd.testing.assert_frame_equal(old[common], new[common])
        assert new.previous_outcome.eq("abort").eq(new.previous_abort.eq(1)).all()
        assert set(new.previous_outcome) == {"correct", "incorrect", "abort"}
        rows = old[["abort"]].copy()
        for label, model in [(old_label, old), (new_label, new)]:
            rows[label] = -np.where(rows.abort.eq(1), np.log(model.predicted), np.log1p(-model.predicted))
        rows["gain"] = rows[old_label] - rows[new_label]
        if COMPARE_TIMED_FIX:
            rows["previous_timed_fix_s"] = new.previous_timed_fix_s
        rows = rows.reset_index()

        for scheme, held in rows.groupby("scheme", sort=False):
            folds = held.groupby("fold").agg(trials=("abort", "size"), aborts=("abort", "sum"),
                                             **{f"{old_label}_log_loss": (old_label, "mean"),
                                                f"{new_label}_log_loss": (new_label, "mean")},
                                             gain=("gain", "mean")).reset_index()
            assert len(folds) == 5
            fold_tables.append(folds.assign(animal=animal, session_type=session_type, scheme=scheme))
            if COMPARE_TIMED_FIX and scheme == "grouped":
                # Descriptive partition of existing predictions; the cutoff never enters the fit.
                cutoff = held.previous_timed_fix_s.quantile(.95)
                by_duration = held.groupby(held.previous_timed_fix_s.ge(cutoff)).agg(
                    trials=("gain", "size"), aborts=("abort", "sum"), sessions=("session", "nunique"),
                    total_gain=("gain", "sum")).rename_axis("at_or_above_p95").reset_index()
                duration_breakdown.append(by_duration.assign(animal=animal, session_type=session_type, p95_s=cutoff))
            sessions = held.groupby("session").agg(n=("gain", "size"), total_gain=("gain", "sum"))
            draw = rng.integers(len(sessions), size=(N_RESAMPLES, len(sessions)))
            boot = sessions.total_gain.to_numpy()[draw].sum(axis=1) / sessions.n.to_numpy()[draw].sum(axis=1)
            low, high = np.quantile(boot, [.025, .975])
            comparisons.append(dict(animal=animal, session_type=session_type, scheme=scheme,
                                    sessions=len(sessions), trials=len(held), aborts=int(held.abort.sum()),
                                    **{f"{old_label}_log_loss": held[old_label].mean(),
                                       f"{new_label}_log_loss": held[new_label].mean()},
                                    gain=held.gain.mean(), gain_percent=100 * held.gain.mean() / held[old_label].mean(),
                                    favorable_folds=int(folds.gain.gt(0).sum()),
                                    gain_low95=low, gain_high95=high))

# %% Trial-weighted scores and paired, fixed-prediction session bootstrap intervals
summary = pd.DataFrame(comparisons)
OUTPUT.mkdir(exist_ok=True)
summary.to_csv(OUTPUT / "paired_validation_scores.csv", index=False)
pd.concat(fold_tables, ignore_index=True).to_csv(OUTPUT / "paired_fold_scores.csv", index=False)
if COMPARE_TIMED_FIX:
    pd.concat(duration_breakdown, ignore_index=True).to_csv(OUTPUT / "gain_by_previous_duration.csv", index=False)
print(summary.to_string(index=False))
