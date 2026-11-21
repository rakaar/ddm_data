"""Do heard |ILD| and ABL on trial t-1 improve abort prediction on trial t?"""

from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf


# %% Parameters
ANIMALS = (92, 98)
SESSION_TYPES = (7, 8, 9)
MAX_PREVIOUS_CHOICE_RT = 1.0
ABS_ILD_REFERENCE = 4.0
ABL_REFERENCE = 40.0
N_SESSION_RESAMPLES = 20_000
HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "led7_abort_valid_previous_sound_comparison"
rng = np.random.default_rng(98)


# %% Score each fit on the same balanced held-out trial groups.
def score_previous_sound(model, test, intercept_shift=0.0):
    eta = model.predict(test, which="linear").to_numpy() + intercept_shift
    y = test.abort.to_numpy()
    actual_loss = np.logaddexp(0, eta) - y * eta
    shuffled_loss = actual_loss.copy()
    sound_terms = ["heard_abs_ild_centered", "heard_abl_centered"]
    sound_eta = (test[sound_terms] @ model.params[sound_terms]).to_numpy()
    strata = [test.session, test.current_led, np.floor(test.progress_100),
              test.previous_in_port_light, test.previous_outcome]
    # Exchange only the paired sound values among comparable heard trials.
    for key, ids in test.groupby(strata, observed=True).indices.items():
        if key[-1] == "abort":
            continue
        shuffled_eta = (eta[ids] - sound_eta[ids])[:, None] + sound_eta[ids][None, :]
        shuffled_loss[ids] = (np.logaddexp(0, shuffled_eta) - y[ids, None] * shuffled_eta).mean(axis=1)
    check = test[["current_led", "abort", "previous_outcome"]].assign(
        actual_loss=actual_loss, shuffled_loss=shuffled_loss)
    heard = check.previous_outcome.ne("abort")
    assert np.array_equal(actual_loss[~heard], shuffled_loss[~heard])
    records = []
    for population, trials in [("all", check), ("after_heard", check.loc[heard])]:
        cells = trials.groupby(["current_led", "abort"])
        assert len(cells) == 4
        # Expected loss for four equal-count subsamples, summed for pooling across folds.
        n = 4 * int(cells.size().min())
        balanced = cells[["actual_loss", "shuffled_loss"]].mean().mean()
        records.append(dict(population=population, sampled_trials=n, actual_total=n * balanced.actual_loss,
                            shuffled_total=n * balanced.shuffled_loss, natural_trials=len(trials),
                            natural_total=trials.actual_loss.sum()))
    return records


# %% Recover the original trial pairs and folds, then fit both models on matched rows.
rows_to_read = ["session", "trial", "scheme", "abort", "current_led", "progress_100",
                "previous_outcome", "previous_in_port_light", "previous_timed_fix_s"]
predictions, coefficients, sample_counts, sound_checks = [], [], [], []
for session_type in SESSION_TYPES:
    source = HERE.parent / "raw_data" / f"LED7_s{session_type}.csv"
    raw = pd.read_csv(source, usecols=["animal", "session", "trial", "success", "abort_event",
                                      "timed_fix", "intended_fix", "ILD", "ABL"],
                      float_precision="round_trip")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    for animal in ANIMALS:
        previous_fit = HERE / f"led7_{animal}_s{session_type}_abort_valid_history_glm_three_outcomes_prev_timed_fix"
        config = json.loads((previous_fit / "run_summary.json").read_text())
        assert config["source_sha256"] == digest
        base_formula = config["formula"]
        formulas = {"baseline": base_formula,
                    "sound": base_formula + " + heard_abs_ild_centered + heard_abl_centered"}
        pairs = pd.read_csv(previous_fit / "heldout_predictions.csv", usecols=rows_to_read,
                            float_precision="round_trip").query("scheme == 'grouped'").drop(columns="scheme")
        # Each grouped-fold row appears once. Join only the true preceding ID in the same session.
        previous = raw.loc[raw.animal.eq(animal)].copy()
        previous["trial"] += 1
        pairs = pairs.merge(previous, on=["session", "trial"], validate="one_to_one", how="left")
        assert pairs.timed_fix.eq(pairs.previous_timed_fix_s).all()
        heard = pairs.success.isin([1, -1])
        assert heard.eq(pairs.previous_outcome.ne("abort")).all()
        assert pairs.abort_event.eq(3).eq(~heard).all()
        previous_rt = pairs.timed_fix - pairs.intended_fix
        keep = ~heard | previous_rt.between(0, MAX_PREVIOUS_CHOICE_RT)
        assert previous_rt[~heard].lt(0).all()
        assert np.isfinite(pairs.loc[heard & keep, ["ILD", "ABL"]]).all().all()
        # Fixed reference levels are shared by both outcomes that heard sound. Previous
        # outcome already supplies a separate intercept for aborts, which heard nothing.
        pairs["heard_abs_ild_centered"] = (pairs.ILD.abs() - ABS_ILD_REFERENCE).where(heard, 0.)
        pairs["heard_abl_centered"] = (pairs.ABL - ABL_REFERENCE).where(heard, 0.)
        data = pairs.loc[keep].copy()
        data["previous_outcome"] = pd.Categorical(data.previous_outcome,
                                                  categories=["correct", "incorrect", "abort"])
        sample_counts.append(dict(animal=animal, session_type=session_type, original_pairs=len(pairs),
                                  excluded_previous_choices=int((~keep).sum()), previous_heard=int((heard & keep).sum()),
                                  previous_abort=int((~heard).sum()), eligible_pairs=len(data)))

        for fold in config["folds"]:
            train = data[data.session.isin(fold["training_sessions"])]
            test = data[data.session.isin(fold["test_sessions"])]
            assert set(train.session).isdisjoint(test.session)
            assert set(test.session) == set(fold["test_sessions"])
            held = test[["animal", "session", "trial", "abort", "current_led", "progress_100",
                         "previous_in_port_light", "previous_outcome"]].copy()
            held = held.assign(session_type=session_type, scheme=fold["scheme"], fold=fold["fold"])
            for label, formula in formulas.items():
                model = smf.glm(formula, data=train, family=sm.families.Binomial(), missing="raise").fit()
                assert model.converged and model.nobs == len(train)
                held[label] = model.predict(test)
                if label == "sound":
                    # Use only this training fold's counts. Every trial stays in the fit.
                    class_counts = train.abort.value_counts()
                    weights = len(train) / (2 * train.abort.map(class_counts))
                    np.testing.assert_allclose(weights.groupby(train.abort).sum(), [len(train) / 2] * 2)
                    weighted = smf.glm(formula, data=train, family=sm.families.Binomial(),
                                       freq_weights=weights, missing="raise").fit()
                    assert weighted.converged and weighted.nobs == len(train)
                    held["balanced_sound_log_odds"] = weighted.predict(test, which="linear")
                    sound_terms = ["heard_abs_ild_centered", "heard_abl_centered"]
                    held["previous_sound_log_odds"] = test[sound_terms] @ weighted.params[sound_terms]
                    # Moving just the intercept to 50:50 leaves all learned predictor slopes intact.
                    shift = np.log(class_counts[0] / class_counts[1])
                    for method, fitted, offset in [("original", model, 0.), ("intercept_only_shift", model, shift),
                                                   ("equal_class_weight", weighted, 0.)]:
                        for record in score_previous_sound(fitted, test, offset):
                            sound_checks.append(dict(animal=animal, session_type=session_type, scheme=fold["scheme"],
                                                     fold=fold["fold"], training=method,
                                                     training_abort_rate=train.abort.mean(), **record))
            predictions.append(held)

        for label, formula in formulas.items():
            model = smf.glm(formula, data=data, family=sm.families.Binomial(), missing="raise").fit(
                cov_type="cluster", cov_kwds={"groups": data.session}, use_t=True)
            assert model.converged
            coefficients.append(model.params.rename("log_odds").to_frame().join(
                model.conf_int().set_axis(["low95", "high95"], axis=1)).rename_axis("term").reset_index()
                .assign(animal=animal, session_type=session_type, model=label))

# %% Score paired held-out probabilities. The session bootstrap keeps each fold's fitted weights fixed.
pred = pd.concat(predictions, ignore_index=True)
keys = ["animal", "session_type", "scheme"]
assert not pred.duplicated(keys + ["session", "trial"]).any()
for label in ("baseline", "sound"):
    p = pred[label]
    assert p.between(0, 1, inclusive="neither").all()
    pred[label + "_loss"] = -np.where(pred.abort.eq(1), np.log(p), np.log1p(-p))
pred["gain"] = pred.baseline_loss - pred.sound_loss
folds = pred.groupby(keys + ["fold"]).agg(
    n=("abort", "size"), aborts=("abort", "sum"), sessions=("session", "nunique"),
    baseline_loss=("baseline_loss", "mean"), sound_loss=("sound_loss", "mean"), gain=("gain", "mean"))
folds["gain_percent"] = 100 * folds.gain / folds.baseline_loss
scores = []
for group, rows in pred.groupby(keys):
    by_session = rows.groupby("session").agg(gain=("gain", "sum"), n=("gain", "size"))
    draw = rng.integers(len(by_session), size=(N_SESSION_RESAMPLES, len(by_session)))
    bootstrap = by_session.gain.to_numpy()[draw].sum(axis=1) / by_session.n.to_numpy()[draw].sum(axis=1)
    low, high = np.quantile(bootstrap, [.025, .975])
    fold_scores = folds.loc[group]
    assert len(fold_scores) == 5
    scores.append(dict(zip(keys, group)) | dict(
        trials=len(rows), aborts=int(rows.abort.sum()), sessions=len(by_session),
        baseline_loss=rows.baseline_loss.mean(), sound_loss=rows.sound_loss.mean(),
        gain=rows.gain.mean(), gain_percent=100 * rows.gain.mean() / rows.baseline_loss.mean(),
        favorable_folds=int(fold_scores.gain.gt(0).sum()), gain_low95=low, gain_high95=high))
scores = pd.DataFrame(scores)
counts = pd.DataFrame(sample_counts)
grouped = scores.query("scheme == 'grouped'").merge(counts, on=["animal", "session_type"], validate="one_to_one")
assert grouped.trials.eq(grouped.eligible_pairs).all()
OUTPUT.mkdir(exist_ok=True)
scores.to_csv(OUTPUT / "paired_validation_scores.csv", index=False)
folds.to_csv(OUTPUT / "paired_fold_scores.csv")
counts.to_csv(OUTPUT / "trial_counts.csv", index=False)
pd.concat(coefficients).to_csv(OUTPUT / "coefficients.csv", index=False)
pred.drop(columns=["baseline_loss", "sound_loss", "gain"]).to_csv(OUTPUT / "heldout_predictions.csv.gz", index=False)
print(scores.to_string(index=False))

# %% Balanced test loss for actual versus shuffled previous sound in the same GLM
fold_checks = pd.DataFrame(sound_checks)
fold_checks.to_csv(OUTPUT / "training_balance_folds.csv", index=False)
sound_scores = fold_checks.groupby(keys + ["training", "population"])[
    ["sampled_trials", "actual_total", "shuffled_total", "natural_trials", "natural_total"]].sum()
sound_scores["actual_loss"] = sound_scores.pop("actual_total") / sound_scores.sampled_trials
sound_scores["shuffled_loss"] = sound_scores.pop("shuffled_total") / sound_scores.sampled_trials
sound_scores["actual_gain_percent"] = 100 * (1 - sound_scores.actual_loss / sound_scores.shuffled_loss)
sound_scores["natural_test_loss"] = sound_scores.pop("natural_total") / sound_scores.natural_trials
sound_scores.to_csv(OUTPUT / "training_balance_comparison.csv")
sound_scores.xs("original", level="training").drop(columns=["natural_trials", "natural_test_loss"]).to_csv(
    OUTPUT / "balanced_previous_sound_shuffle.csv")
