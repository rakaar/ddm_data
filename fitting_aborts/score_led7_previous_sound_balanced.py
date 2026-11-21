"""Rescore the two previous-sound GLMs on balanced samples from each held-out fold."""

from pathlib import Path

import numpy as np
import pandas as pd


# %% Parameters and held-out trial probabilities (baseline, baseline + previous sound)
N_DRAWS = 2_000
SEED = 98
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "led7_abort_valid_previous_sound_comparison"
predictions = pd.read_csv(RESULTS / "heldout_predictions.csv.gz", float_precision="round_trip")
trial_keys = ["animal", "session_type", "session", "trial"]
assert not predictions.duplicated(["scheme", *trial_keys]).any()
raw_columns = [*trial_keys, "abort_event", "success", "LED_trial"]
current = pd.concat([
    pd.read_csv(HERE.parent / "raw_data" / f"LED7_s{s}.csv", usecols=raw_columns)
    for s in sorted(predictions.session_type.unique())
])
rows = predictions.merge(current, on=trial_keys, validate="many_to_one", how="left")
assert rows.LED_trial.isin([0, 1]).all()
assert rows.abort.eq(1).eq(rows.abort_event.eq(3)).all()
assert rows.abort.eq(0).eq(rows.success.isin([-1, 1])).all()
loss_columns = ["baseline_loss", "sound_loss"]
for model, loss in zip(["baseline", "sound"], loss_columns):
    p = rows[model]
    assert p.between(0, 1, inclusive="neither").all()
    rows[loss] = -np.where(rows.abort.eq(1), np.log(p), np.log1p(-p))


# %% Sample without replacement within current outcome x current LED in each test fold.
# Pool selected trials across the five folds, giving each selected trial one vote.
rng = np.random.default_rng(SEED)
summary, fold_records = [], []
keys = ["animal", "session_type", "scheme"]
for group, trials in rows.groupby(keys):
    labels = dict(zip(keys, group))
    draw_sums = np.zeros((N_DRAWS, len(loss_columns)))
    expected_sums = np.zeros(len(loss_columns))
    n_balanced = 0
    assert trials.fold.nunique() == 5
    for fold, test in trials.groupby("fold"):
        cells = test.groupby(["abort", "LED_trial"])
        counts = cells.size()
        if len(counts) != 4:
            raise ValueError(f"Cannot balance all four groups for {labels}, fold {fold}: {counts}")
        per_cell = int(counts.min())
        fold_sums = np.zeros_like(draw_sums)
        # The two losses in a sampled row always come from the very same trial.
        for _, cell in cells:
            losses = cell[loss_columns].to_numpy()
            if len(cell) == per_cell:
                fold_sums += losses.sum(axis=0)
            else:
                for draw in range(N_DRAWS):
                    selected = rng.choice(len(cell), size=per_cell, replace=False)
                    fold_sums[draw] += losses[selected].sum(axis=0)
        # Each cell supplies exactly 25% of every fold sample. Its full mean gives
        # the exact expected loss under repeated balanced draws.
        exact = cells[loss_columns].mean().mean(axis=0).to_numpy()
        n_fold = 4 * per_cell
        expected_sums += n_fold * exact
        draw_sums += fold_sums
        n_balanced += n_fold
        fold_records.append(dict(**labels, fold=fold, trials=len(test), abort_on=counts[1, 1],
                                 abort_off=counts[1, 0], valid_on=counts[0, 1], valid_off=counts[0, 0],
                                 sampled_per_cell=per_cell, sampled_trials=n_fold,
                                 mean_baseline_loss=fold_sums[:, 0].mean()/n_fold,
                                 mean_sound_loss=fold_sums[:, 1].mean()/n_fold,
                                 expected_baseline_loss=exact[0], expected_sound_loss=exact[1]))

    draws = draw_sums / n_balanced
    baseline, sound = draws.mean(axis=0)
    gain_percent = 100 * (draws[:, 0] - draws[:, 1]) / draws[:, 0]
    low, high = np.quantile(gain_percent, [.025, .975])
    exact_base, exact_sound = expected_sums / n_balanced
    summary.append(dict(**labels, n_draws=N_DRAWS, seed=SEED, eligible_trials=len(trials),
                        sampled_trials=n_balanced, sampled_per_cell=n_balanced//4,
                        mean_baseline_loss=baseline, mean_sound_loss=sound,
                        gain_percent=100 * (baseline-sound)/baseline,
                        draw_p025_gain_percent=low, draw_p975_gain_percent=high,
                        expected_baseline_loss=exact_base, expected_sound_loss=exact_sound,
                        expected_gain_percent=100 * (exact_base-exact_sound)/exact_base))


# %% Save pooled losses and the four test counts in every fold.
scores = pd.DataFrame(summary)
scores.to_csv(RESULTS / "balanced_subsample_scores.csv", index=False)
pd.DataFrame(fold_records).to_csv(RESULTS / "balanced_subsample_folds.csv", index=False)
print(scores.to_string(index=False))
