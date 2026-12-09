# %%
"""Two forest plots of raw-scale fixed effects from the balanced full-data refits."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

# %% Share the axis for a given coefficient across models.
out = Path(__file__).resolve().parents[2] / "docs/assets/results/2026-12-04"
data = pd.read_csv(out / "led7_subsampled_coefficients.csv")
panels = {
    "previous_reward": ("Previous reward", "success[t−1] == 1"),
    "previous_abort": ("Previous abort", "abort_event[t−1] == 3"),
    "previous_LED_experienced": ("Previous light exposure", "previous_LED_experienced"),
    "intended_fix": ("Stimulus onset", "intended_fix[t]  ·  per second"),
    "(Intercept)": ("Intercept", "reference log odds"),
    "gap": ("LED not experienced since last trial", "LED_free_gap_s[t]  ·  per second after light"),
}
colors = ["#20639B", "#A95220", "#147461"]
for model, title in [("baseline", "Baseline"), ("with_gap", "Baseline + LED not experienced since last trial")]:
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.6))
    fig.subplots_adjust(left=.085, right=.985, bottom=.16, top=.79, wspace=.51, hspace=.88)
    fig.text(.04,.937,title, fontsize=24, weight="bold", color="#182d40")
    fig.text(.04,.878,"Abort GLMM   ·   Six rats   ·   50/50 subsampled outcomes   ·   Both models include intended_fix[t]", fontsize=14)
    for ax, (term, (label, column)) in zip(axes.flat, panels.items()):
        both = data[data.term == term]
        plot = both[both.model == model].sort_values("session_type")
        if plot.empty:
            ax.set_visible(False)
            continue
        lo, hi = min(0., both.lower_95.min()), max(0., both.upper_95.max())
        pad = (hi - lo) * .075
        ax.set_xlim(lo - pad, hi + pad)
        ax.axvline(0, color="#777", lw=1, ls="--")
        ticks = []
        for y, (row, color) in enumerate(zip(plot.itertuples(), colors)):
            mark = "***" if row.p < .001 else "**" if row.p < .01 else "*" if row.p < .05 else "ns"
            ticks.append(f"Type {row.session_type}  {mark}")
            ax.errorbar(row.beta, y, xerr=[[row.beta-row.lower_95], [row.upper_95-row.beta]],
                        fmt="o", color=color, ms=7, lw=2, capsize=4)
        ax.set_yticks(range(3), ticks)
        ax.set_ylim(2.55,-.55)
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(label, loc="left", fontsize=12 if term == "gap" else 15, weight="bold", pad=23)
        ax.text(0,1.05,column,transform=ax.transAxes, fontsize=10, color="#415769")
    fig.text(.04,.07,"Dots show β (log odds of abort); bars show 95% Wald confidence intervals. Each predictor has its own x-axis.",fontsize=13)
    fig.text(.04,.025,"Two-sided Wald tests:  * p < 0.05     ** p < 0.01     *** p < 0.001     ns = p ≥ 0.05   ·   Unadjusted for multiple tests",fontsize=12)
    fig.savefig(out / f"led7_subsampled_coefficients_{model}.png", dpi=170)
    plt.close(fig)
