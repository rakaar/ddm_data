"""Compare the same previous-trial GLM across the three LED7 session types."""

from pathlib import Path
import json
import os

import numpy as np
import pandas as pd


# %% Parameters
ANIMAL = int(os.environ.get("LED7_ANIMAL", "98"))
SESSION_TYPES = (7, 8, 9)
N_RESAMPLES = 20_000
SEED = 98
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / f"led7_{ANIMAL}_abort_valid_history_glm_comparison"


# %% Pair real and shuffled loss on each held-out trial, then resample sessions
# The intervals describe variation across held-out recording sessions for the
# saved predictions. The GLM coefficients are held fixed during resampling.
rng = np.random.default_rng(SEED)
gain_draws = {}
session_scores = []
validation = []
expected_design = None
for session_type in SESSION_TYPES:
    directory = HERE / f"led7_{ANIMAL}_s{session_type}_abort_valid_history_glm"
    config = json.loads((directory / "run_summary.json").read_text())
    assert config["animal"] == ANIMAL and config["session_type"] == session_type
    design = (config["formula"], config["progress_unit"])
    if expected_design is None:
        expected_design = design
    assert expected_design == design
    assert config["full_fit_converged"] and all(fold["converged"] for fold in config["folds"])
    pred = pd.read_csv(directory / "heldout_predictions.csv")
    scores = pd.read_csv(directory / "validation_scores.csv", dtype={"fold": str})
    totals = scores.loc[scores.fold.eq("all")].set_index("scheme")

    for scheme, trials in pred.groupby("scheme", sort=False):
        y, p = trials.abort.to_numpy(), trials.predicted.to_numpy()
        trial_loss = -np.where(y == 1, np.log(p), np.log1p(-p))
        trials = trials.assign(gain=trials.shuffled_history_loss - trial_loss)
        session = trials.groupby(["session", "fold"]).agg(
            trials=("gain", "size"), gain_sum=("gain", "sum")).reset_index()
        assert session.session.is_unique
        session["history_gain"] = session.gain_sum / session.trials
        session_scores.append(session.assign(session_type=session_type, scheme=scheme))
        gain = session.gain_sum.sum() / session.trials.sum()
        row = totals.loc[scheme]
        np.testing.assert_allclose([len(trials), trial_loss.mean(), gain],
                                   [row.n_trials, row.log_loss, row.history_gain], atol=1e-12)

        draws = rng.integers(len(session), size=(N_RESAMPLES, len(session)))
        boot_gain = (session.gain_sum.to_numpy()[draws].sum(axis=1)
                     / session.trials.to_numpy()[draws].sum(axis=1))
        gain_draws[session_type, scheme] = boot_gain
        low, high = np.quantile(boot_gain, [.025, .975])
        folds = scores.loc[scores.scheme.eq(scheme) & scores.fold.ne("all")]
        validation.append(dict(session_type=session_type, scheme=scheme, test_sessions=len(session),
                               test_trials=len(trials), n_aborts=int(y.sum()), abort_fraction=y.mean(),
                               log_loss=row.log_loss, shuffled_log_loss=row.shuffled_history_log_loss,
                               history_gain=gain, history_gain_low95=low, history_gain_high95=high,
                               favorable_folds=int(folds.history_gain.gt(0).sum()), n_folds=len(folds)))


# %% Compare gains in the trial-weighted held-out scores across session types
comparison = pd.DataFrame(validation).set_index(["session_type", "scheme"])
contrasts = []
for scheme in ("grouped", "forward"):
    for larger, reference in ((8, 7), (9, 7), (8, 9)):
        difference = comparison.loc[(larger, scheme), "history_gain"] - comparison.loc[(reference, scheme), "history_gain"]
        draws = gain_draws[larger, scheme] - gain_draws[reference, scheme]
        low, high = np.quantile(draws, [.025, .975])
        contrasts.append(dict(scheme=scheme, session_type=larger, reference_type=reference,
                              gain_difference=difference, low95=low, high95=high))
OUTPUT.mkdir(exist_ok=True)
comparison.to_csv(OUTPUT / "validation_comparison.csv")
pd.DataFrame(contrasts).to_csv(OUTPUT / "history_gain_differences.csv", index=False)
pd.concat(session_scores).to_csv(OUTPUT / "heldout_session_scores.csv", index=False)
print(comparison.to_string())
print(pd.DataFrame(contrasts).to_string(index=False))
