"""Verify matched test sets, summarize candidate AUROCs, and shuffle the longer-history score."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LinearSegmentedColormap
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


# %% Inputs and comparisons
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "led7_parallel_history_candidate_results"
REFERENCE = HERE / "led7_abort_valid_recent_abort_comparison"
N_SHUFFLES = 500
rng = np.random.default_rng(98)
labels = {"longer_state": "Longer abort history", "outcome_wait": "Previous RT by outcome",
          "light_dose": "Previous time under LED", "earlier_lit_abort": "Light during t−2/t−3 abort",
          "history_joint": "All four history additions", "entry_latency": "Current port-entry latency"}
keys = ["animal", "session_type", "scheme"]
trial_id = keys + ["fold", "session", "trial"]
old = pd.read_csv(REFERENCE / "heldout_scores.csv.gz", float_precision="round_trip").set_index(trial_id)
score_tables, contrast_tables = [], []
for name in [*labels, "entry_conditioned_history"]:
    path = RESULTS / name
    scored = pd.read_csv(path / "heldout_scores.csv.gz", float_precision="round_trip").set_index(trial_id)
    assert scored.index.equals(old.index)
    common = ["abort", "older_abort", "current_led", "test_weight"]
    if name != "entry_conditioned_history":
        common.append("with_older_abort")
    pd.testing.assert_frame_equal(scored[common], old[common], check_exact=True)
    table = pd.read_csv(path / "balanced_auroc.csv")
    baseline = "current_entry" if name == "entry_conditioned_history" else "with_older_abort"
    table = table.rename(columns={baseline: "baseline_auroc", "with_candidate": "candidate_auroc"})
    for group, rows in scored.groupby(level=keys):
        rec = table.set_index(keys).loc[group]
        for field, target in [(baseline, "baseline_auroc"), ("with_candidate", "candidate_auroc")]:
            auc = roc_auc_score(rows.abort, rows[field], sample_weight=rows.test_weight)
            np.testing.assert_allclose(auc, rec[target], atol=1e-12)
    score_tables.append(table.assign(candidate=name, baseline=baseline))
    contrast_tables.append(pd.read_csv(path / "type_contrasts.csv").assign(candidate=name, baseline=baseline))
scores = pd.concat(score_tables, ignore_index=True)
scores.to_csv(RESULTS / "all_scores.csv", index=False)
pd.concat(contrast_tables, ignore_index=True).to_csv(RESULTS / "all_type_contrasts.csv", index=False)


# %% Does the t-4+ history need to belong to this specific part of the held-out session?
# Keep the other predictors fixed. Only sample an earlier donor in the same
# stratum: a later trial's history could include the target trial's outcome.
pred = pd.read_csv(RESULTS / "longer_state" / "heldout_scores.csv.gz", float_precision="round_trip")
checks = []
for group, rows in pred.groupby(keys):
    rows = rows.reset_index(drop=True)
    strata = ["fold", "session", "trial_block_100", "current_led", "previous_outcome",
              "previous_in_port_light", "older_abort"]
    ids = rows.groupby(strata, sort=False).ngroup().to_numpy()
    order = np.lexsort((rows.trial.to_numpy(), ids))
    sorted_ids = ids[order]
    positions = np.arange(len(order))
    first = np.maximum.accumulate(np.where(np.r_[True, np.diff(sorted_ids) != 0], positions, 0))
    n_earlier = positions - first
    contribution = rows.longer_state_contribution.to_numpy()
    eta, weights, y = rows.with_candidate.to_numpy(), rows.test_weight.to_numpy(), rows.abort.to_numpy()
    actual = roc_auc_score(y, eta, sample_weight=weights)
    shuffled = np.empty(N_SHUFFLES)
    for i in range(N_SHUFFLES):
        # With no earlier match, retain the actual contribution on that trial.
        donor = order[first + (rng.random(len(order)) * n_earlier).astype(int)]
        score = eta[order] + (contribution[donor] - contribution[order])
        shuffled[i] = roc_auc_score(y[order], score, sample_weight=weights[order])
    checks.append(dict(zip(keys, group)) | dict(
        actual_auroc=actual, shuffled_auroc=shuffled.mean(), actual_minus_shuffled=actual-shuffled.mean(),
        n_shuffles=N_SHUFFLES, mc_se=shuffled.std(ddof=1)/np.sqrt(N_SHUFFLES),
        fraction_weight_with_earlier_donor=np.average(n_earlier > 0, weights=weights[order])))
pd.DataFrame(checks).to_csv(RESULTS / "longer_state_test_shuffle.csv", index=False)


# %% Comparable gains only; the current-only comparator has a different reference and is in all_scores.csv.
cmap = LinearSegmentedColormap.from_list("gain", ["#ab4b30", "#f8f8f4", "#277078"])
limit = .025
norm = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.7))
fig.subplots_adjust(left=.185, right=.985, top=.70, bottom=.15, wspace=.11)
fig.text(.04, .95, "Change in balanced test AUROC", fontsize=21, va="top", weight="bold")
fig.text(.04, .865, "Each cell is the change from the same GLM, which already includes history from the previous three trials.",
         fontsize=10.5, color="#40494c")
for ax, (scheme, title) in zip(axes, [("grouped", "Five held-out session folds"), ("forward", "Predicting later sessions")]):
    table = (scores[scores.scheme.eq(scheme)].pivot(index="candidate", columns=["animal", "session_type"], values="gain")
             .loc[list(labels)].sort_index(axis=1))
    values = table.to_numpy()
    ax.imshow(values, cmap=cmap, norm=norm, aspect="auto")
    ax.set_title(title, pad=39, fontsize=13, weight="semibold")
    for x, name in [(1, "Rat 92"), (4, "Rat 98")]:
        ax.text(x, 1.025, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=10)
    ax.axvline(2.5, color="white", lw=3)
    ax.axhline(4.5, color="white", lw=3)
    for (y, x), v in np.ndenumerate(values):
        ax.text(x, y, f"{v:+.4f}", ha="center", va="center", fontsize=9.5,
                color="white" if abs(v) >= .016 else "#192c30")
    ax.set_xticks(range(6), [f"Type {int(s)}" for _, s in table.columns], fontsize=9)
    ax.set_yticks(range(len(labels)), list(labels.values()) if scheme == "grouped" else [""]*len(labels), fontsize=10)
    ax.tick_params(length=0, pad=5)
    ax.spines[:].set_visible(False)
fig.text(.04, .035, "Positive values indicate better ranking of aborts. Training balances outcomes. Test scoring balances outcome and current LED assignment.",
         fontsize=9.5, color="#40494c")
fig.savefig(RESULTS / "candidate_auroc_gains.png", dpi=160, facecolor="white")
plt.close(fig)
