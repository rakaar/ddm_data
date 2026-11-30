"""Extend the LED7 history fits with trial fraction, a session intercept, and raw or log center-entry time."""
import argparse
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import expit, roots_hermitenorm
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from features import FITS, RESULTS
from session_intercept_likelihood import SessionInterceptLikelihood
from three_lag_design import session_design

# %% Start from the exact published rows, folds, weights and model 7 coefficients.
RATS = (92, 93, 98, 99, 100, 103)
TYPES = (7, 8, 9)
prior = RESULTS / "history_only_glms_six_rats"
fraction_dir = RESULTS / "history_trial_fraction_six_rats"
raw_entry_dir = RESULTS / "history_trial_fraction_entry_time_six_rats"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--add-time-to-cnp", nargs="?", const="raw", choices=("raw", "log1p"),
                    help="Fit model 10 with raw seconds or model 11 with log(1 + seconds).")
entry_scale = parser.parse_args().add_time_to_cnp
reference_dir, out, mixed_experiment, entry_terms = prior, fraction_dir, 9, []
if entry_scale == "raw":
    reference_dir, out, mixed_experiment, entry_terms = fraction_dir, raw_entry_dir, 10, ["time_to_CNP"]
elif entry_scale == "log1p":
    reference_dir, out = raw_entry_dir, RESULTS / "history_trial_fraction_log_entry_time_six_rats"
    mixed_experiment, entry_terms = 11, ["log1p_time_to_CNP"]
experiments = (mixed_experiment,) if entry_terms else (8, 9)
out.mkdir(exist_ok=True)
keys = ["animal", "session_type", "session", "trial"]
reference_cols = keys + ["fold", "weight", "led", "abort", "probability_7"]
if entry_terms:
    reference_cols += ["probability_9"]
    model9 = pd.read_csv(fraction_dir / "fold_estimates.csv", float_precision="round_trip").query("experiment == 9")
    model9 = model9.set_index(["animal", "session_type", "fold"], verify_integrity=True)
if entry_scale == "log1p":
    reference_cols += ["probability_10"]
reference = pd.read_csv(reference_dir / "heldout_probabilities.csv.gz", float_precision="round_trip",
                        usecols=reference_cols)
reference = reference.set_index(keys, verify_integrity=True).sort_index()
coefs = pd.read_csv(prior / "fold_coefficients.csv", float_precision="round_trip").query("experiment == 7")
base_terms = coefs.term.drop_duplicates().tolist()
assert base_terms[0] == "const" and len(base_terms) == 17
coefs = coefs.pivot(index=["animal", "session_type", "fold"], columns="term", values="beta")[base_terms]
raw = {st: pd.read_csv(FITS.parent / "raw_data" / f"LED7_s{st}.csv", float_precision="round_trip") for st in TYPES}
nodes, masses = roots_hermitenorm(41)
masses /= np.sqrt(2 * np.pi)


def fit_rat_type(key):
    rat, st = key
    ref = reference.loc[key, :].copy()
    sessions = ref.index.get_level_values("session").to_numpy()
    original = raw[st].loc[raw[st].animal.eq(rat)].groupby("session")
    designs = {}
    for session, group in ref.groupby(level="session"):
        all_trials = original.get_group(session)
        ids = group.index.get_level_values("trial")
        design = session_design(all_trials, ids)
        first, last = all_trials.trial.min(), all_trials.trial.max()
        assert last > first
        design["trial_fraction"] = (ids - first) / (last - first)
        if entry_terms:
            design["time_to_CNP"] = all_trials.set_index("trial").loc[ids, "time_to_CNP"]
            assert np.isfinite(design.time_to_CNP).all() and design.time_to_CNP.ge(0).all()
            np.testing.assert_array_equal(design.log1p_time_to_CNP, np.log1p(design.time_to_CNP))
        designs[session] = design
    frame = pd.concat(designs, names=["session", "trial"]).loc[ref.index]
    np.testing.assert_array_equal(frame.abort, ref.abort)
    np.testing.assert_array_equal(frame.LED_trial, ref.led)
    assert frame.trial_fraction.between(0, 1).all()
    y = ref.abort.to_numpy()
    cells = 2 * y + ref.led.to_numpy()
    estimates = []
    for fold in range(1, 6):
        test = ref.fold.eq(fold).to_numpy()
        train = ~test
        assert set(sessions[train]).isdisjoint(sessions[test])
        counts = np.bincount(cells[train], minlength=4)
        weights = train.sum() / (4 * counts[cells[train]])
        older = frame.older_abort_fraction.to_numpy()[train]
        seen = np.isfinite(older)
        fill = np.average(older[seen], weights=weights[seen])
        cols = base_terms + ["trial_fraction"] + entry_terms
        x = frame.assign(const=1.)[cols].fillna({"older_abort_fraction": fill}).to_numpy()
        x_train, x_test = x[train], x[test]
        np.testing.assert_allclose(expit(x_test[:, :len(base_terms)] @ coefs.loc[(rat, st, fold)].to_numpy()),
                                   ref.loc[test, "probability_7"], atol=1e-10, rtol=0)
        if entry_terms:
            saved = model9.loc[(rat, st, fold)]
            eta9 = x_test[:, :-1] @ saved[cols[:-1]].to_numpy()
            np.testing.assert_allclose(expit(eta9[:, None] + saved.session_sd * nodes) @ masses,
                                       ref.loc[test, "probability_9"], atol=1e-10, rtol=0)

        glm = sm.GLM(y[train], x_train, family=sm.families.Binomial(), freq_weights=weights).fit(tol=1e-10)
        assert glm.converged and np.isfinite(glm.params).all()
        if not entry_terms:
            ref.loc[test, "probability_8"] = glm.predict(x_test)
            estimates.append(dict(animal=rat, session_type=st, fold=fold, experiment=8, **dict(zip(cols, glm.params))))

        # Center and scale for numerical conditioning only. Store both models in the original units.
        center = np.average(x_train, axis=0, weights=weights)
        scale = np.sqrt(np.average((x_train - center)**2, axis=0, weights=weights))
        center[0], scale[0] = 0., 1.
        scale[scale == 0] = 1.
        z_train = (x_train - center) / scale
        initial = glm.params * scale
        initial[0] += glm.params @ center
        train_sessions = sessions[train]
        loss = SessionInterceptLikelihood(z_train, y[train], weights, train_sessions, ridge=0.)
        null_loss = loss(np.r_[initial, 0.])[0]
        opt = minimize(loss, np.r_[initial, .25], method="L-BFGS-B", jac=True,
                       bounds=[(None, None)] * len(cols) + [(0, None)],
                       options={"ftol": 1e-14, "gtol": 1e-5, "maxiter": 500, "maxls": 40})
        assert opt.success and opt.fun <= null_loss + 1e-6, (key, fold, opt.message)
        fine = SessionInterceptLikelihood(z_train, y[train], weights, train_sessions, ridge=0., nodes=19)
        fine_loss, gradient = fine(opt.x)
        assert abs(fine_loss - opt.fun) < 1e-4 and np.max(abs(gradient)) / len(weights) < 1e-5
        sd = opt.x[-1]
        beta = opt.x[:-1] / scale
        beta[0] -= beta @ center
        if sd < 1e-6:
            p = glm.predict(x_train)
            session_scores = np.add.reduceat(weights * (y[train] - p), loss.starts)
            assert session_scores @ session_scores <= np.sum(weights * p * (1 - p)) + 1e-3
            # At the zero-variance boundary the mixed fit equals the corresponding ordinary GLM.
            beta, sd = glm.params, 0.
        prob = expit((x_test @ beta)[:, None] + sd * nodes) @ masses if sd else glm.predict(x_test)
        ref.loc[test, f"probability_{mixed_experiment}"] = prob
        estimates.append(dict(animal=rat, session_type=st, fold=fold, experiment=mixed_experiment, session_sd=sd,
                              **dict(zip(cols, beta))))
    scores = []
    for experiment in experiments:
        prob = ref[f"probability_{experiment}"]
        assert prob.between(0, 1).all()
        scores.append(dict(animal=rat, session_type=st, experiment=experiment, trials=len(ref),
                           sessions=len(designs), test_auroc=roc_auc_score(y, prob, sample_weight=ref.weight)))
    print(f"Finished rat {rat}, type {st}", flush=True)
    return scores, estimates, ref.assign(animal=rat, session_type=st).reset_index()


# %% Append only the new scores to the published series. Save fold estimates and held-out predictions.
with threadpool_limits(limits=1), ThreadPoolExecutor(max_workers=4) as pool:
    results = list(pool.map(fit_rat_type, [(rat, st) for rat in RATS for st in TYPES]))
added = pd.DataFrame([row for result in results for row in result[0]])
previous = pd.read_csv(reference_dir / "five_fold_auroc.csv", float_precision="round_trip")
scores = pd.concat([previous, added]).sort_values(["animal", "session_type", "experiment"])
scores.to_csv(out / "five_fold_auroc.csv", index=False)
pd.DataFrame([row for result in results for row in result[1]]).to_csv(out / "fold_estimates.csv", index=False)
pd.concat([result[2] for result in results], ignore_index=True).to_csv(out / "heldout_probabilities.csv.gz", index=False)
