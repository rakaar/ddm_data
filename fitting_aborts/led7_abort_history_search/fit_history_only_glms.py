"""Fit seven nested history-only binomial GLMs on the saved LED7 session folds."""
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import roc_auc_score
from threadpoolctl import threadpool_limits

from features import FITS, RESULTS
from three_lag_design import session_design

# %% One independent model per rat, session type, experiment and training fold.
RATS = (92, 93, 98, 99, 100, 103)
TYPES = (7, 8, 9)
TERM_COUNTS = (2, 3, 4, 5, 10, 15, 16)
LAG_FIELDS = ("in_port_light", "rewarded", "timed_fix", "aborted", "timed_MT")
terms = [f"{field}_t{lag}" for lag in (1, 2, 3) for field in LAG_FIELDS] + ["older_abort_fraction"]
key = ["animal", "session_type", "session", "trial"]
out = RESULTS / "history_only_glms_six_rats"
out.mkdir(exist_ok=True)
reference = pd.read_csv(
    RESULTS / "three_lag_abort_accuracy/heldout_predictions.csv.gz",
    usecols=key + ["abort", "led", "weight", "fold"], float_precision="round_trip",
)
reference = reference.loc[reference.animal.isin(RATS)].set_index(key, verify_integrity=True).sort_index()

# %% History is built on original session rows, before selecting the fixed scoring population.
scores, predictions, coefficients = [], [], []
with threadpool_limits(limits=1):
    for st in TYPES:
        raw = pd.read_csv(FITS.parent / "raw_data" / f"LED7_s{st}.csv", float_precision="round_trip")
        for rat in RATS:
            ref = reference.loc[(rat, st), :].copy()
            sessions = ref.index.get_level_values("session")
            source = raw.loc[raw.animal.eq(rat)].groupby("session")
            designs = {session: session_design(source.get_group(session), group.index.get_level_values("trial"))
                       for session, group in ref.groupby(level="session")}
            frame = pd.concat(designs, names=["session", "trial"]).loc[ref.index]
            np.testing.assert_array_equal(frame.abort, ref.abort)
            np.testing.assert_array_equal(frame.LED_trial, ref.led)
            assert ref.groupby(level="session").fold.nunique().eq(1).all()
            assert np.isfinite(frame[terms[:-1]]).all().all()
            np.testing.assert_array_equal(frame.older_abort_fraction.isna(), frame.older_trials.eq(0))
            y = ref.abort.to_numpy()
            cells = 2 * y + ref.led.to_numpy()
            for fold in range(1, 6):
                test = ref.fold.eq(fold).to_numpy()
                train = ~test
                assert set(sessions[train]).isdisjoint(sessions[test])
                test_counts = np.bincount(cells[test], minlength=4)
                np.testing.assert_allclose(ref.weight[test], test_counts.min() / test_counts[cells[test]])
                train_counts = np.bincount(cells[train], minlength=4)
                weights = train.sum() / (4 * train_counts[cells[train]])
                earlier = frame.older_abort_fraction.to_numpy()[train]
                observed = np.isfinite(earlier)
                fill = np.average(earlier[observed], weights=weights[observed])
                x = sm.add_constant(frame[terms].fillna({"older_abort_fraction": fill}), has_constant="add")
                for experiment, count in enumerate(TERM_COUNTS, start=1):
                    cols = ["const", *terms[:count]]
                    model = sm.GLM(y[train], x.loc[train, cols], family=sm.families.Binomial(), freq_weights=weights)
                    fit = model.fit(maxiter=100, tol=1e-10)
                    assert fit.converged and np.isfinite(fit.params).all(), (rat, st, fold, experiment)
                    ref.loc[test, f"probability_{experiment}"] = fit.predict(x.loc[test, cols])
                    for column, beta in fit.params.items():
                        coefficients.append((rat, st, fold, experiment, column, beta))
            for experiment in range(1, 8):
                prob = ref[f"probability_{experiment}"]
                assert prob.between(0, 1).all()
                scores.append(dict(animal=rat, session_type=st, experiment=experiment, trials=len(ref),
                                   sessions=sessions.nunique(), test_auroc=roc_auc_score(y, prob, sample_weight=ref.weight)))
            predictions.append(ref.assign(animal=rat, session_type=st).reset_index())
            print(f"Finished rat {rat}, type {st}", flush=True)

# %% Scores use pooled out-of-fold predictions. The constant chance line needs no fit.
summary = pd.DataFrame(scores).sort_values(["animal", "session_type", "experiment"])
summary.to_csv(out / "five_fold_auroc.csv", index=False)
pd.DataFrame(coefficients, columns=["animal", "session_type", "fold", "experiment", "term", "beta"]).to_csv(
    out / "fold_coefficients.csv", index=False)
pd.concat(predictions, ignore_index=True).to_csv(out / "heldout_probabilities.csv.gz", index=False)
print(summary.pivot_table(index="experiment", columns="session_type", values="test_auroc", aggfunc="max"))
