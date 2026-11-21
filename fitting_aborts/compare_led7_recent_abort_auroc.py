"""Paired balanced AUROC for recent abort history or the subsequent heard |ILD| by outcome interaction."""

import argparse
import hashlib
import json
import os
from importlib import import_module
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score


# %% Parameters
ANIMALS = (92, 98)
SESSION_TYPES = (7, 8, 9)
N_BOOT = 2_000
HERE = Path(__file__).resolve().parent
PREVIOUS = HERE / "led7_abort_valid_previous_sound_comparison"
OUTPUT = HERE / "led7_abort_valid_recent_abort_comparison"
history_modules = ("light_dose", "longer_state", "outcome_wait", "earlier_lit_abort")
candidate_modules = {name: (name,) for name in (*history_modules, "entry_latency")}
candidate_modules["history_joint"] = history_modules
candidate_modules["entry_conditioned_history"] = ("entry_latency", *history_modules)
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--candidate", choices=candidate_modules)
candidate = parser.parse_args().candidate
TEST_ILD_INTERACTION = os.environ.get("LED7_ILD_OUTCOME_INTERACTION", "0") == "1"
base_name, added_name = "previous_model", "with_older_abort"
if candidate:
    if TEST_ILD_INTERACTION:
        raise ValueError("History candidates use the reference model without the ILD-outcome interaction.")
    OUTPUT = HERE / "led7_parallel_history_candidate_results" / candidate
    base_name = "current_entry" if candidate == "entry_conditioned_history" else "with_older_abort"
    added_name = "with_candidate"
elif TEST_ILD_INTERACTION:
    OUTPUT = HERE / "led7_abort_valid_ild_outcome_interaction_comparison"
    base_name, added_name = "with_older_abort", "with_ild_outcome_interaction"
rng = np.random.default_rng(98)


# %% Recover the previous analysis rows, then look up the exact within-session trial IDs.
prior = pd.read_csv(PREVIOUS / "heldout_predictions.csv.gz", float_precision="round_trip")
keys = ["session", "trial"]
heldout, counts, fold_scores = [], [], []
for session_type in SESSION_TYPES:
    source = HERE.parent / "raw_data" / f"LED7_s{session_type}.csv"
    core = ["animal", *keys, "abort_event", "success", "intended_fix", "timed_fix", "ILD", "ABL"]
    raw = pd.read_csv(source, usecols=None if candidate else core, float_precision="round_trip")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    for animal in ANIMALS:
        directory = HERE / f"led7_{animal}_s{session_type}_abort_valid_history_glm_three_outcomes_prev_timed_fix"
        config = json.loads((directory / "run_summary.json").read_text())
        assert config["source_sha256"] == digest
        formula = config["formula"] + " + heard_abs_ild_centered + heard_abl_centered"
        if TEST_ILD_INTERACTION:
            formula += " + older_abort"
        additional_term = "incorrect_ild" if TEST_ILD_INTERACTION else "older_abort"
        saved = prior.loc[prior.animal.eq(animal) & prior.session_type.eq(session_type)]
        # Every eligible row occurs exactly once in grouped test predictions, including
        # those used as training rows in the separate forward validation.
        pairs = saved.loc[saved.scheme.eq("grouped"), [*keys, "abort", "current_led", "progress_100",
                              "previous_in_port_light", "previous_outcome"]].copy().reset_index(drop=True)
        assert not pairs.duplicated(keys).any()
        records = raw.loc[raw.animal.eq(animal)].set_index(keys, verify_integrity=True)
        past = {}
        for lag in (1, 2, 3):
            ids = pd.MultiIndex.from_arrays([pairs.session, pairs.trial - lag], names=keys)
            past[lag] = records.reindex(ids).reset_index(drop=True)
        heard = pairs.previous_outcome.ne("abort")
        assert past[1].success.isin([-1, 1]).eq(heard).all()
        assert past[1].abort_event.eq(3).eq(~heard).all()
        assert (past[1].timed_fix - past[1].intended_fix)[heard].between(0, 1).all()
        pairs["heard_abs_ild_centered"] = (past[1].ILD.abs() - 4.).where(heard, 0.)
        pairs["heard_abl_centered"] = (past[1].ABL - 40.).where(heard, 0.)
        pairs["previous_timed_fix_s"] = past[1].timed_fix
        pairs["previous_outcome"] = pd.Categorical(pairs.previous_outcome,
                                                   categories=["correct", "incorrect", "abort"])
        # A valid choice at t-2 or t-3 is classified by outcome alone. The previous-choice
        # RT cutoff belongs to t-1. Gaps or other outcomes are excluded from both models.
        known = [(past[k].abort_event.eq(3) | past[k].success.isin([-1, 1])) for k in (2, 3)]
        pairs["older_abort"] = (past[2].abort_event.eq(3) | past[3].abort_event.eq(3)).astype(int)
        if TEST_ILD_INTERACTION:
            # The existing ILD slope applies after a correct or incorrect choice. This
            # single contrast changes it only after an incorrect choice that heard sound.
            pairs["incorrect_ild"] = pairs.heard_abs_ild_centered.where(past[1].success.eq(-1), 0.)
            assert pairs.loc[~heard, ["heard_abs_ild_centered", "heard_abl_centered", "incorrect_ild"]].eq(0).all().all()
        data = pairs.loc[known[0] & known[1]].copy()
        specs = {base_name: formula, added_name: formula + " + " + additional_term}
        if candidate:
            data = data.assign(animal=animal, session_type=session_type)
            source_rows = raw.loc[raw.animal.eq(animal)].sort_values(keys)
            additions = {}
            for module_name in candidate_modules[candidate]:
                feature_fn = import_module("led7_parallel_history_candidates." + module_name).make_features
                extra = feature_fn(data, source_rows)
                assert extra.index.equals(data.index) and np.isfinite(extra.to_numpy()).all()
                assert len(extra.columns) and data.columns.intersection(extra.columns).empty
                additions[module_name] = list(extra.columns)
                data = data.join(extra)
            full = formula + " + older_abort"
            added_terms = [term for terms in additions.values() for term in terms]
            specs = {base_name: full, added_name: full + " + " + " + ".join(added_terms)}
            if candidate == "entry_conditioned_history":
                specs[base_name] = "abort ~ progress_100 + current_led + " + " + ".join(additions["entry_latency"])
        retained_sessions = set(data.session)
        empty_sessions = sorted(set(pairs.session) - retained_sessions)
        counts.append(dict(animal=animal, session_type=session_type, original=len(pairs), retained=len(data),
                           excluded=len(pairs)-len(data), older_abort_yes=int(data.older_abort.sum()),
                           sessions_without_complete_history=" ".join(map(str, empty_sessions))))

        for split in config["folds"]:
            train = data.loc[data.session.isin(split["training_sessions"])]
            test = data.loc[data.session.isin(split["test_sessions"])]
            assert set(train.session) == retained_sessions.intersection(split["training_sessions"])
            assert set(test.session) == retained_sessions.intersection(split["test_sessions"])
            assert len(test) and set(train.session).isdisjoint(test.session)
            saved_test = saved.loc[saved.scheme.eq(split["scheme"]) & saved.fold.eq(split["fold"])]
            assert pd.MultiIndex.from_frame(test[keys]).isin(pd.MultiIndex.from_frame(saved_test[keys])).all()
            train_weights = len(train) / (2 * train.abort.map(train.abort.value_counts()))
            np.testing.assert_allclose(train_weights.groupby(train.abort).sum(), [len(train)/2] * 2)
            held = test[[*keys, "abort", "current_led", "older_abort"]].copy()
            labels = dict(animal=animal, session_type=session_type, scheme=split["scheme"], fold=split["fold"])
            for name, spec in specs.items():
                fit = smf.glm(spec, data=train, family=sm.families.Binomial(),
                              freq_weights=train_weights, missing="raise").fit()
                assert fit.converged and fit.nobs == len(train)
                held[name] = fit.predict(test, which="linear")
                if candidate == "longer_state" and name == added_name:
                    held["longer_state_contribution"] = fit.params["longer_abort_fraction"] * test.longer_abort_fraction
                    held["trial_block_100"] = np.floor(test.progress_100).astype(int)
                    held["previous_outcome"] = test.previous_outcome
                    held["previous_in_port_light"] = test.previous_in_port_light
            cell_counts = held.groupby(["abort", "current_led"]).size()
            assert len(cell_counts) == 4
            m = cell_counts.min()
            held["test_weight"] = m / held.groupby(["abort", "current_led"]).trial.transform("size")
            heldout.append(held.assign(**labels))
            aucs = {name: roc_auc_score(held.abort, held[name], sample_weight=held.test_weight)
                    for name in (base_name, added_name)}
            fold_scores.append(dict(**labels, training_trials=len(train), test_trials=len(test),
                                    balanced_trials=4*m, **aucs, gain=aucs[added_name]-aucs[base_name]))


# %% Paired pooled out-of-fold AUROC and session-level uncertainty with fixed predictions.
def auc_from_ranks(ranks, y, weights):
    # Weighted fraction of abort/valid pairs ranked correctly, with half credit for ties.
    size = ranks.max() + 1
    aborts = np.bincount(ranks[y], weights=weights[y], minlength=size)
    valids = np.bincount(ranks[~y], weights=weights[~y], minlength=size)
    return (aborts @ (valids.cumsum() - 0.5 * valids)) / (aborts.sum() * valids.sum())


pred = pd.concat(heldout, ignore_index=True)
folds = pd.DataFrame(fold_scores)
summary = []
draws_by_group = {}
group_keys = ["animal", "session_type", "scheme"]
assert not pred.duplicated(group_keys + keys).any()
for group, rows in pred.groupby(group_keys):
    labels = dict(zip(group_keys, group))
    y = rows.abort.to_numpy(dtype=bool)
    ranks = [np.unique(rows[name], return_inverse=True)[1] for name in (base_name, added_name)]
    weights = rows.test_weight.to_numpy()
    old, new = [auc_from_ranks(rank, y, weights) for rank in ranks]
    np.testing.assert_allclose([old, new], [roc_auc_score(y, rows[name], sample_weight=weights)
                               for name in (base_name, added_name)], atol=1e-12)
    # Draw whole test sessions with replacement within each original fold; rebalance
    # that draw to 25% per cell. Paired draws evaluate both models on the same trials.
    sessions = rows[["fold", "session"]].drop_duplicates().reset_index(drop=True)
    assert sessions.session.is_unique
    session_id = sessions.set_index("session").index.get_indexer(rows.session)
    strata = (4*(rows.fold-1) + 2*rows.abort + rows.current_led).to_numpy(dtype=int)
    session_cells = np.zeros((len(sessions), 20), dtype=int)
    np.add.at(session_cells, (session_id, strata), 1)
    mult = np.zeros((N_BOOT, len(sessions)), dtype=int)
    for ids in sessions.groupby("fold").indices.values():
        mult[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=N_BOOT)
    boot_counts = mult @ session_cells
    # All four cells are required in each fold to define this balanced metric.
    gains = np.full(N_BOOT, np.nan)
    for draw, (repeats, cells) in enumerate(zip(mult, boot_counts)):
        if (cells == 0).any():
            continue
        target = cells.reshape(5, 4).min(axis=1).repeat(4)
        w = repeats[session_id] * (target/cells)[strata]
        gains[draw] = auc_from_ranks(ranks[1], y, w) - auc_from_ranks(ranks[0], y, w)
    low, high = np.nanquantile(gains, [.025, .975])
    draws_by_group[group] = gains
    group_folds = folds.set_index(group_keys).sort_index().loc[group]
    assert len(group_folds) == 5
    summary.append(dict(**labels, test_trials=len(rows), sessions=len(sessions),
                        balanced_trials=group_folds.balanced_trials.sum(), **{base_name: old, added_name: new},
                        gain=new-old, favorable_folds=int(group_folds.gain.gt(0).sum()),
                        session_boot_low95=low, session_boot_high95=high, usable_session_draws=np.isfinite(gains).sum()))

OUTPUT.mkdir(exist_ok=True, parents=True)
scores = pd.DataFrame(summary)
scores.to_csv(OUTPUT / "balanced_auroc.csv", index=False)
folds.to_csv(OUTPUT / "balanced_auroc_by_fold.csv", index=False)
pd.DataFrame(counts).to_csv(OUTPUT / "trial_counts.csv", index=False)
pred.to_csv(OUTPUT / "heldout_scores.csv.gz", index=False)
if candidate:
    # Session numbers are disjoint across types here; draw indices pair independent
    # within-type session resamples. The resulting contrast tests the incremental gain.
    assert pred.groupby(["animal", "session"]).session_type.nunique().eq(1).all()
    observed = scores.set_index(group_keys)
    contrasts = []
    for animal in ANIMALS:
        for scheme in ("grouped", "forward"):
            ref = (animal, 7, scheme)
            for s in (8, 9):
                target = (animal, s, scheme)
                gain_difference = draws_by_group[target] - draws_by_group[ref]
                lo, hi = np.nanquantile(gain_difference, [.025, .975])
                contrasts.append(dict(animal=animal, scheme=scheme, session_type=s, reference_type=7,
                                      gain_minus_type7=observed.loc[target, "gain"] - observed.loc[ref, "gain"],
                                      low95=lo, high95=hi, usable_session_draws=np.isfinite(gain_difference).sum()))
    pd.DataFrame(contrasts).to_csv(OUTPUT / "type_contrasts.csv", index=False)
    (OUTPUT / "formulas.json").write_text(json.dumps(specs, indent=2) + "\n")
print(scores.to_string(index=False))
