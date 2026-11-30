"""Balanced held-out AUROC of the class-weighted previous-sound GLM."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# %% Parameters
RESULTS = Path(__file__).resolve().parent / "led7_abort_valid_previous_sound_comparison"
N_SHUFFLES = 1_000
SEED = 98
rng = np.random.default_rng(SEED)
pred = pd.read_csv(RESULTS / "heldout_predictions.csv.gz", float_precision="round_trip")
keys = ["animal", "session_type", "scheme"]
assert not pred.duplicated(keys + ["session", "trial"]).any()


# %% Balance each fold to its smallest outcome x LED cell; pool held-out trial scores.
scores, fold_scores = [], []
for group, trials in pred.groupby(keys):
    trials = trials.reset_index(drop=True)
    labels = dict(zip(keys, group))
    counts = trials.groupby(["fold", "abort", "current_led"]).size()
    assert len(counts) == 5 * 4 and (counts > 0).all()
    per_cell = counts.groupby("fold").min()
    cell_n = trials.groupby(["fold", "abort", "current_led"]).abort.transform("size")
    # AUC is an average over abort/valid pairs. Each member is sampled in a
    # different cell, so their joint inclusion probability is the product of the
    # two weights. This gives the exact mean AUC across the balanced subsamples.
    weights = trials.fold.map(per_cell) / cell_n
    y = trials.abort.to_numpy()
    eta = trials.balanced_sound_log_odds.to_numpy()
    actual = roc_auc_score(y, eta, sample_weight=weights)
    for fold, rows in trials.groupby("fold"):
        fold_scores.append(dict(**labels, fold=fold, balanced_trials=4 * per_cell[fold],
                                actual_auroc=roc_auc_score(rows.abort, rows.balanced_sound_log_odds,
                                                          sample_weight=weights.loc[rows.index])))

    # Permute the contribution of the paired sound values only among comparable
    # heard trials. The current outcome is never part of the shuffle strata.
    trials["block_100"] = np.floor(trials.progress_100).astype(int)
    heard = trials.loc[trials.previous_outcome.ne("abort")]
    strata = ["fold", "session", "current_led", "block_100", "previous_in_port_light", "previous_outcome"]
    donor_group = heard.groupby(strata, sort=False).ngroup().to_numpy()
    order = np.argsort(donor_group, kind="stable")
    positions = heard.index.to_numpy()[order]
    donor_group = donor_group[order]
    contribution = trials.previous_sound_log_odds.to_numpy()
    assert (contribution[trials.previous_outcome.eq("abort")] == 0).all()
    shuffled_aucs = np.empty(N_SHUFFLES)
    shuffled_eta = eta.copy()
    for i in range(N_SHUFFLES):
        # Randomly order donors within each group; each donor is used once.
        donor = positions[np.lexsort((rng.random(len(positions)), donor_group))]
        shuffled_eta[positions] = eta[positions] + (contribution[donor] - contribution[positions])
        shuffled_aucs[i] = roc_auc_score(y, shuffled_eta, sample_weight=weights)
    scores.append(dict(**labels, folds=len(per_cell), eligible_trials=len(trials),
                       balanced_trials=4 * per_cell.sum(), actual_auroc=actual,
                       shuffled_sound_auroc=shuffled_aucs.mean(),
                       actual_minus_shuffled=actual - shuffled_aucs.mean(),
                       shuffle_mc_se=shuffled_aucs.std(ddof=1) / np.sqrt(N_SHUFFLES),
                       n_shuffles=N_SHUFFLES, seed=SEED))


# %% Save the pooled and individual-fold AUROCs
scores = pd.DataFrame(scores)
scores.to_csv(RESULTS / "balanced_auroc.csv", index=False)
pd.DataFrame(fold_scores).to_csv(RESULTS / "balanced_auroc_by_fold.csv", index=False)
print(scores.to_string(index=False))
