"""Held-out LED-aligned fixation-abort rates by history at t-2 and t-3."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance


# %% Parameters
HERE = Path(__file__).resolve().parent
SOURCE = HERE / "led7_abort_valid_recent_abort_comparison" / "heldout_scores.csv.gz"
OUTPUT = HERE / "led7_heldout_recent_abort_timing"
ANIMALS = [92, 98]
TYPES = [7, 8, 9]
BIN_MS = 40
VIEW_MS = (-800, 800)
N_BOOT = 4_000
rng = np.random.default_rng(98)


# %% Restore the unique grouped test rows, and check their actual outcomes and history.
keys = ["animal", "session", "trial"]
held = pd.read_csv(SOURCE, usecols=[*keys, "scheme", "fold", "session_type", "current_led", "older_abort", "abort"])
held = held.loc[held.scheme.eq("grouped") & held.animal.isin(ANIMALS) & held.session_type.isin(TYPES)]
assert not held.duplicated(["session_type", *keys]).any()
parts = []
for session_type, rows in held.groupby("session_type"):
    raw = pd.read_csv(HERE.parent / "raw_data" / f"LED7_s{session_type}.csv", float_precision="round_trip",
                      usecols=[*keys, "LED_trial", "abort_event", "success", "timed_fix", "LED_onset_time"])
    trials = rows.merge(raw, on=keys, validate="one_to_one", how="left")
    assert trials.current_led.eq(trials.LED_trial).all() and trials.LED_onset_time.notna().all()
    assert trials.abort.eq(1).eq(trials.abort_event.eq(3)).all()
    assert trials.abort.eq(0).eq(trials.success.isin([-1, 1])).all()
    records = raw.set_index(keys)
    previous_aborts = []
    for lag in (2, 3):
        ids = pd.MultiIndex.from_arrays([trials.animal, trials.session, trials.trial - lag], names=keys)
        past = records.reindex(ids)
        assert (past.abort_event.eq(3) | past.success.isin([-1, 1])).all()
        previous_aborts.append(past.abort_event.eq(3).to_numpy())
    np.testing.assert_array_equal(trials.older_abort, np.logical_or(*previous_aborts))
    # The standardized CSV onset is measured from fixation start in all three types.
    trials["aligned_s"] = (trials.timed_fix - trials.LED_onset_time).where(trials.abort.eq(1))
    parts.append(trials)
data = pd.concat(parts, ignore_index=True)
times_ms = 1000 * data.aligned_s.dropna()
left = min(VIEW_MS[0], int(np.floor(times_ms.min()/BIN_MS)) * BIN_MS)
right = max(VIEW_MS[1], (1 + int(np.floor(times_ms.max()/BIN_MS))) * BIN_MS)
edges_ms = np.arange(left, right + BIN_MS, BIN_MS)
edges = edges_ms / 1000


# %% Rates use all eligible trials in a history group; timing contrasts use timed aborts.
# Resample whole sessions within folds. Each resample is shared across histories and LEDs.
curves, groups, effects, comparisons = [], [], [], []
effect_draws = {}
for (animal, session_type), block in data.groupby(["animal", "session_type"]):
    sessions = block[["fold", "session"]].drop_duplicates().sort_values(["fold", "session"]).reset_index(drop=True)
    assert sessions.session.is_unique and sessions.fold.nunique() == 5
    session_index = pd.Index(sessions.session)
    mult = np.zeros((N_BOOT, len(sessions)), dtype=int)
    for ids in sessions.groupby("fold").indices.values():
        mult[:, ids] = rng.multinomial(len(ids), np.full(len(ids), 1/len(ids)), size=N_BOOT)
    for led, panel in block.groupby("current_led"):
        labels = dict(animal=animal, session_type=session_type, current_led=led)
        stats, boot_stats = {}, {}
        for h, rows in panel.groupby("older_abort"):
            sess = session_index.get_indexer(rows.session)
            n_by_session = np.bincount(sess, minlength=len(sessions))
            timed = rows.aligned_s.notna().to_numpy()
            t = rows.aligned_s.to_numpy()[timed]
            hist = np.zeros((len(sessions), len(edges)-1), dtype=int)
            bins = np.searchsorted(edges, t, side="right") - 1
            assert ((bins >= 0) & (bins < hist.shape[1])).all()
            np.add.at(hist, (sess[timed], bins), 1)
            hist_counts = hist.sum(axis=0)
            counts = np.column_stack([n_by_session, np.bincount(sess, weights=rows.abort, minlength=len(sessions)),
                                      hist.sum(axis=1), hist[:, edges_ms[:-1] >= 0].sum(axis=1)])
            n, aborts, n_timed, post = counts.sum(axis=0).astype(int)
            assert n == len(rows) and n_timed == len(t) and post == (t >= 0).sum()
            n_boot, abort_boot, timed_boot, post_boot = (mult @ counts).T
            assert (n_boot > 0).all() and (timed_boot > 0).all()
            rate = hist_counts / (n * BIN_MS/1000)
            boot_rates = (mult @ hist) / (n_boot[:, None] * BIN_MS/1000)
            low, high = np.quantile(boot_rates, [.025, .975], axis=0)
            curves.append(pd.DataFrame(dict(**labels, older_abort=h, left_ms=edges_ms[:-1], right_ms=edges_ms[1:],
                                            eligible=n, abort_count=hist_counts, rate_per_s=rate,
                                            pointwise_low95=low, pointwise_high95=high)))
            stats[h] = dict(abort_pct=100*aborts/n, post_pct=100*post/n_timed, median_ms=1000*np.median(t))
            boot_stats[h] = dict(abort_pct=100*abort_boot/n_boot, post_pct=100*post_boot/timed_boot)
            groups.append(dict(**labels, older_abort=h, trials=n, sessions=rows.session.nunique(), aborts=aborts,
                               timed_aborts=n_timed, post_aborts=post, missing_timing=aborts-n_timed,
                               in_display=((t >= VIEW_MS[0]/1000) & (t < VIEW_MS[1]/1000)).sum(), **stats[h]))
        effect = dict(**labels)
        for measure in ("abort_pct", "post_pct"):
            delta = boot_stats[1][measure] - boot_stats[0][measure]
            effect_draws[animal, session_type, led, measure] = delta
            effect["delta_" + measure] = stats[1][measure] - stats[0][measure]
            effect[measure + "_low95"], effect[measure + "_high95"] = np.quantile(delta, [.025, .975])
        effect["delta_median_ms"] = stats[1]["median_ms"] - stats[0]["median_ms"]
        # Full distribution timing difference, in ms: mean absolute separation of matched quantiles.
        events = panel.dropna(subset=["aligned_s"]).sort_values("aligned_s")
        t = events.aligned_s.to_numpy()
        h = events.older_abort.to_numpy(dtype=bool)
        sess = session_index.get_indexer(events.session)
        dist = 1000 * wasserstein_distance(t[h], t[~h])
        dist_boot = np.empty(N_BOOT)
        for start in range(0, N_BOOT, 100):
            w = mult[start:start+100, sess]
            wh, wn = w*h, w*(~h)
            cdf_diff = wh.cumsum(axis=1)/wh.sum(axis=1)[:, None] - wn.cumsum(axis=1)/wn.sum(axis=1)[:, None]
            dist_boot[start:start+len(w)] = 1000*(np.abs(cdf_diff[:, :-1]) @ np.diff(t))
        effect["timing_distance_ms"] = dist
        effect_draws[animal, session_type, led, "distance_ms"] = dist_boot
        effects.append(effect)

effects = pd.DataFrame(effects).set_index(["animal", "session_type", "current_led"])
for animal in ANIMALS:
    # Each rat's recording sessions are disjoint across types, so the draws can be paired independently.
    assert data.loc[data.animal.eq(animal)].groupby("session").session_type.nunique().eq(1).all()
    for led in (0, 1):
        for s in (8, 9):
            ref, test = effects.loc[(animal, 7, led)], effects.loc[(animal, s, led)]
            comparison = dict(animal=animal, current_led=led, session_type=s, reference_type=7)
            for measure, field in [("post_pct", "delta_post_pct"), ("distance_ms", "timing_distance_ms")]:
                delta = effect_draws[animal, s, led, measure] - effect_draws[animal, 7, led, measure]
                comparison[field + "_minus_s7"] = test[field] - ref[field]
                comparison[field + "_minus_s7_low95"], comparison[field + "_minus_s7_high95"] = np.quantile(delta, [.025, .975])
            comparisons.append(comparison)


# %% Save the full-support counts and estimates before drawing the display window.
OUTPUT.mkdir(exist_ok=True)
curves = pd.concat(curves, ignore_index=True)
groups = pd.DataFrame(groups)
comparisons = pd.DataFrame(comparisons)
curves.to_csv(OUTPUT / "rate_bins.csv", index=False)
groups.to_csv(OUTPUT / "group_counts_and_timing.csv", index=False)
effects.to_csv(OUTPUT / "history_effects.csv")
comparisons.to_csv(OUTPUT / "history_effect_vs_type7.csv", index=False)


# %% One shared-scale grid, with LED conditions and animals shown separately.
colors = ["#326782", "#b24c22"]
fig, axes = plt.subplots(4, 3, figsize=(13.5, 10.1), sharex=True, sharey=True)
fig.subplots_adjust(left=.127, right=.984, top=.835, bottom=.112, wspace=.13, hspace=.24)
fig.text(.127, .963, "Fixation aborts around scheduled LED onset", fontsize=23, weight="bold", va="top")
handles = [Line2D([0], [0], color=c, lw=2.3) for c in colors]
fig.legend(handles, ["No abort at t−2 or t−3", "Abort at t−2 or t−3"], frameon=False, ncol=2,
           loc="upper left", bbox_to_anchor=(.12, .929), fontsize=11, handlelength=2.6, columnspacing=2.4)
visible = curves[curves.left_ms.ge(VIEW_MS[0]) & curves.right_ms.le(VIEW_MS[1])]
peak = visible.pointwise_high95.max()
for row, (animal, led) in enumerate([(a, l) for a in ANIMALS for l in (0, 1)]):
    for col, s in enumerate(TYPES):
        ax = axes[row, col]
        ax.grid(axis="y", color="#e4e8e9", linewidth=.7)
        ax.set_axisbelow(True)
        ax.axvline(0, color="#444b4e", lw=.9, ls=(0, (3, 3)))
        for h, color in enumerate(colors):
            c = visible.loc[visible.animal.eq(animal) & visible.current_led.eq(led)
                            & visible.session_type.eq(s) & visible.older_abort.eq(h)].sort_values("left_ms")
            x = np.r_[c.left_ms, c.right_ms.iloc[-1]]
            ax.fill_between(x, np.r_[c.pointwise_low95, c.pointwise_low95.iloc[-1]],
                            np.r_[c.pointwise_high95, c.pointwise_high95.iloc[-1]],
                            step="post", color=color, alpha=.13, linewidth=0)
            ax.stairs(c.rate_per_s, x, baseline=None, color=color, lw=1.65)
        ax.set_xlim(*VIEW_MS)
        ax.set_ylim(0, peak*1.055)
        ax.set_xticks([-800, -400, 0, 400, 800])
        ax.tick_params(labelsize=9, length=3, color="#737d80")
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#a4adb0")
        if row == 0:
            ax.set_title(f"Type {s}", fontsize=13, weight="semibold", pad=8)
    pos = axes[row, 0].get_position()
    fig.text(.075, (pos.y0+pos.y1)/2, f"Rat {animal}\nLED {'ON' if led else 'OFF'}",
             ha="center", va="center", fontsize=11, weight="semibold", linespacing=1.5)
fig.text(.022, .47, "Aborts per eligible trial per second", va="center", rotation=90, fontsize=12)
fig.text(.55, .056, "Time from scheduled LED onset (ms)", ha="center", fontsize=12)
fig.text(.127, .018, "40 ms bins. Bands show pointwise 95% session-bootstrap intervals. On LED-OFF trials, zero is the scheduled time only.",
         fontsize=9, color="#485358")
fig.savefig(OUTPUT / "heldout_led_aligned_abort_rates.png", dpi=160, facecolor="white")
plt.close(fig)
print(effects.round(2).to_string())
print(comparisons.round(2).to_string(index=False))
