"""One-animal logistic GLM for LED7 fixation aborts versus valid choices."""

from pathlib import Path
import hashlib
import json
import os

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
import statsmodels.api as sm
import statsmodels.formula.api as smf


# %% Parameters
ANIMAL = int(os.environ.get("LED7_ANIMAL", "98"))
SESSION_TYPE = int(os.environ.get("LED7_SESSION_TYPE", "7"))
OUTCOME_CODING = os.environ.get("LED7_OUTCOME_CODING", "binary")
INCLUDE_PREVIOUS_TIMED_FIX = os.environ.get("LED7_PREV_TIMED_FIX", "0") == "1"
if OUTCOME_CODING not in ("binary", "three"):
    raise ValueError("LED7_OUTCOME_CODING must be binary or three.")
if INCLUDE_PREVIOUS_TIMED_FIX and OUTCOME_CODING != "three":
    raise ValueError("The duration comparison uses the three-outcome baseline.")
history_term = "previous_outcome" if OUTCOME_CODING == "three" else "previous_abort"
history_levels = ["correct", "incorrect", "abort"] if OUTCOME_CODING == "three" else [0, 1]
N_FOLDS = 5
PROGRESS_UNIT = 100
FORMULA = f"abort ~ progress_100 + current_led + {history_term} * previous_in_port_light"
HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "raw_data" / f"LED7_s{SESSION_TYPE}.csv"
OUTPUT = HERE / f"led7_{ANIMAL}_s{SESSION_TYPE}_abort_valid_history_glm"
BASELINE = OUTPUT
if OUTCOME_CODING == "three":
    OUTPUT = HERE / f"{BASELINE.name}_three_outcomes"
if INCLUDE_PREVIOUS_TIMED_FIX:
    BASELINE = OUTPUT
    OUTPUT = HERE / f"{BASELINE.name}_prev_timed_fix"
    FORMULA += " + previous_timed_fix_s"


# %% Build history in the ordered trial stream, before removing other outcomes
columns = ["animal", "session_type", "training_level", "repeat_trial", "session", "trial",
           "trial_start", "LED_trial", "abort_event", "success", "timed_fix", "LED_onset_time"]
raw = pd.read_csv(SOURCE, usecols=columns, float_precision="round_trip")
stream = raw.loc[raw.animal.eq(ANIMAL) & raw.session_type.eq(SESSION_TYPE)
                 & raw.training_level.eq(16) & (raw.repeat_trial.isin([0, 2]) | raw.repeat_trial.isna())].copy()
stream = stream.sort_values(["session", "trial"]).reset_index(drop=True)
assert not stream.duplicated(["session", "trial"]).any()
assert stream.LED_trial.isin([0, 1]).all()
stream[["session", "trial", "current_led"]] = stream[["session", "trial", "LED_trial"]].astype(int)
is_abort = stream.abort_event.eq(3)
is_valid = stream.success.isin([-1, 1])
assert not (is_abort & is_valid).any()
stream["abort"] = np.select([is_abort, is_valid], [1, 0], default=np.nan)

# Standardized CSV onset is already in seconds from fixation start.
known_on = (stream.current_led.eq(1) & stream.timed_fix.notna() & stream.LED_onset_time.notna()
            & stream.timed_fix.ne(stream.LED_onset_time))
stream["in_port_light"] = np.select(
    [stream.current_led.eq(0), known_on], [0, stream.timed_fix.gt(stream.LED_onset_time)], default=np.nan)
groups = stream.groupby("session", sort=False)
stream["progress_100"] = (stream.trial - groups.trial.transform("min")) / PROGRESS_UNIT
previous = groups[["trial", "abort", "in_port_light"]].shift()
stream[["previous_abort", "previous_in_port_light"]] = previous[["abort", "in_port_light"]]
stream["pair_status"] = np.select(
    [stream.abort.isna(), previous.trial.ne(stream.trial - 1),
     previous.abort.isna(), previous.in_port_light.isna()],
    ["other current outcome", "no adjacent predecessor", "other previous outcome", "unknown previous exposure"],
    default="included")
data = stream.loc[stream.pair_status.eq("included"),
                  ["session", "trial", "abort", "current_led", "progress_100",
                   "previous_abort", "previous_in_port_light"]].copy()
binary = ["abort", "previous_abort", "previous_in_port_light"]
data[binary] = data[binary].astype(int)
if OUTCOME_CODING == "three":
    prev_success = groups.success.shift().loc[data.index]
    assert prev_success.loc[data.previous_abort.eq(0)].isin([-1, 1]).all()
    data[history_term] = pd.Categorical(
        np.select([data.previous_abort.eq(1), prev_success.eq(-1)], ["abort", "incorrect"], default="correct"),
        categories=history_levels)
if INCLUDE_PREVIOUS_TIMED_FIX:
    # The CSV gives the preceding trial's measured port hold in seconds.
    data["previous_timed_fix_s"] = groups.timed_fix.shift().loc[data.index]
    if not np.isfinite(data.previous_timed_fix_s).all():
        raise ValueError("Missing previous timed_fix would change the paired trial set.")
session_starts = groups.trial_start.min().sort_values()
has_pairs = session_starts.index.isin(data.session)
session_order = session_starts.index[has_pairs].to_numpy()


# %% Two session-level validations of the same prespecified formula
# Contiguous test blocks for grouped five-fold CV. The forward check uses
# the first half as initial training, then predicts successive new blocks.
plans = []
for fold, test_sessions in enumerate(np.array_split(session_order, N_FOLDS), 1):
    train_sessions = session_order[~np.isin(session_order, test_sessions)]
    plans.append(("grouped", fold, train_sessions, test_sessions))
history_end = len(session_order) // 2
for fold, test_sessions in enumerate(np.array_split(session_order[history_end:], N_FOLDS), 1):
    plans.append(("forward", fold, session_order[:history_end], test_sessions))
    history_end += len(test_sessions)

if OUTCOME_CODING == "three":
    baseline_config = json.loads((BASELINE / "run_summary.json").read_text())
    assert baseline_config["source_sha256"] == hashlib.sha256(SOURCE.read_bytes()).hexdigest()
    for (scheme, fold, train, test), saved in zip(plans, baseline_config["folds"], strict=True):
        assert (scheme, fold) == (saved["scheme"], saved["fold"])
        assert train.tolist() == saved["training_sessions"] and test.tolist() == saved["test_sessions"]

def fit_glm(rows):
    fit = smf.glm(FORMULA, data=rows, family=sm.families.Binomial()).fit(
        cov_type="cluster", cov_kwds={"groups": rows.session}, use_t=True)
    if not fit.converged or not np.isfinite(fit.params).all():
        raise RuntimeError("Binomial GLM did not converge to finite coefficients.")
    return fit


predictions = []
fold_records = []
for scheme, fold, train_sessions, test_sessions in plans:
    train = data.loc[data.session.isin(train_sessions)]
    test = data.loc[data.session.isin(test_sessions)].copy()
    assert set(train.session).isdisjoint(test.session) and len(test) > 0
    fit = fit_glm(train)
    test["predicted"] = fit.predict(test)
    test["training_rate"] = train.abort.mean()
    test["scheme"], test["fold"] = scheme, fold

    # Keep each target trial's intercept, LED and progress. Use each trial in
    # its stratum once as the donor of the entire previous-trial history.
    strata = [test.session, test.current_led, np.floor(test.progress_100)]
    current_eta = (fit.params["Intercept"] + fit.params["current_led"] * test.current_led
                   + fit.params["progress_100"] * test.progress_100).to_numpy()
    history_eta = fit.predict(test, which="linear").to_numpy() - current_eta
    target = test.abort.to_numpy()
    shuffled_loss = np.empty(len(test))
    for positions in test.groupby(strata).indices.values():
        eta = current_eta[positions, None] + history_eta[None, positions]
        shuffled_loss[positions] = (np.logaddexp(0, eta) - target[positions, None] * eta).mean(axis=1)
    test["shuffled_history_loss"] = shuffled_loss
    predictions.append(test)
    fold_records.append(dict(scheme=scheme, fold=fold, training_sessions=train_sessions.tolist(),
                             test_sessions=test_sessions.tolist(), training_trials=len(train),
                             test_trials=len(test), converged=fit.converged))

pred = pd.concat(predictions, ignore_index=True)
assert not pred.duplicated(["scheme", "session", "trial"]).any()
assert len(pred.loc[pred.scheme.eq("grouped")]) == len(data)
metrics = []
for scheme, block in pred.groupby("scheme", sort=False):
    for fold, rows in [("all", block), *block.groupby("fold")]:
        loss = log_loss(rows.abort, rows.predicted, labels=[0, 1])
        metrics.append(dict(scheme=scheme, fold=fold, n_trials=len(rows), n_aborts=rows.abort.sum(),
                            observed_rate=rows.abort.mean(), predicted_rate=rows.predicted.mean(),
                            log_loss=loss, training_rate_log_loss=log_loss(rows.abort, rows.training_rate, labels=[0, 1]),
                            shuffled_history_log_loss=rows.shuffled_history_loss.mean(),
                            history_gain=rows.shuffled_history_loss.mean()-loss,
                            brier=brier_score_loss(rows.abort, rows.predicted),
                            roc_auc=roc_auc_score(rows.abort, rows.predicted)))


# %% Final fit and observed vs held-out predicted abort fractions
final_fit = fit_glm(data)
coefficients = pd.DataFrame({"log_odds": final_fit.params, "cluster_se": final_fit.bse,
                             "log_odds_low95": final_fit.conf_int()[0], "log_odds_high95": final_fit.conf_int()[1]})
coefficients.index.name = "term"
effects = []
for outcome in history_levels:
    contrast = np.zeros(len(final_fit.params))
    contrast[final_fit.params.index.get_loc("previous_in_port_light")] = 1.
    if outcome != history_levels[0]:
        term = f"{history_term}[T.{outcome}]" if OUTCOME_CODING == "three" else history_term
        contrast[final_fit.params.index.get_loc(f"{term}:previous_in_port_light")] = 1.
    result = final_fit.t_test(contrast)
    low, high = np.exp(result.conf_int()[0])
    effects.append({history_term: outcome, "exposure_odds_ratio": np.exp(result.effect.item()),
                    "low95": low, "high95": high})

calibration = pred.groupby(["scheme", "current_led", history_term, "previous_in_port_light"], observed=True).agg(
    trials=("abort", "size"), aborts=("abort", "sum"), observed_rate=("abort", "mean"),
    predicted_rate=("predicted", "mean")).reset_index()
OUTPUT.mkdir(exist_ok=True)
pred.to_csv(OUTPUT / "heldout_predictions.csv", index=False)
pd.DataFrame(metrics).to_csv(OUTPUT / "validation_scores.csv", index=False)
calibration.to_csv(OUTPUT / "observed_vs_predicted.csv", index=False)
coefficients.to_csv(OUTPUT / "coefficients.csv")
pd.DataFrame(effects).to_csv(OUTPUT / "previous_exposure_odds_ratios.csv", index=False)
summary = dict(animal=ANIMAL, session_type=SESSION_TYPE, formula=FORMULA, source=str(SOURCE),
               previous_outcome_coding=OUTCOME_CODING, previous_outcome_levels=history_levels,
               source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), progress_unit=PROGRESS_UNIT,
               pair_counts=stream.pair_status.value_counts().to_dict(), folds=fold_records,
               sessions_without_eligible_pairs=session_starts.index[~has_pairs].tolist(),
               full_fit_converged=final_fit.converged, covariance="clustered by recording session, t intervals")
(OUTPUT / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(pd.DataFrame(metrics).query("fold == 'all'").to_string(index=False))
print(calibration.query("scheme == 'grouped'").to_string(index=False))
print(pd.DataFrame(effects).to_string(index=False))
print(f"Saved {OUTPUT}")
