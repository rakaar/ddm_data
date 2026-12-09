# %%
"""Plot the combined model in the result book's per-predictor coefficient format."""
from pathlib import Path
from statistics import NormalDist
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

# %% Balanced full-data refits, one per session type
out = Path(__file__).resolve().parent / "results/subsampled_current_exposure_with_gap"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--outcome-factor", action="store_true", help="Plot the treatment-coded previous-outcome fit.")
current = parser.add_mutually_exclusive_group()
current.add_argument("--assignment", action="store_true", help="Plot the nominal LED_trial fit with categorical previous outcome.")
current.add_argument("--no-current-led", action="store_true", help="Plot the reduced fit with no current LED predictor.")
current.add_argument("--interactions", choices=["history", "history_and_gap"], help="Plot all weights from the fitted LED assignment interaction model.")
args = parser.parse_args()
assignment = args.assignment or bool(args.interactions)
factor = args.outcome_factor or assignment or args.no_current_led
if args.no_current_led:
    out = out.with_name("subsampled_no_current_led_with_gap_outcome_factor")
elif assignment:
    out = out.with_name("subsampled_led_assignment_with_gap_outcome_factor")
elif factor:
    out = out.with_name(out.name + "_outcome_factor")
if args.interactions:
    out = out.with_name(out.name + "_" + args.interactions)
data = pd.read_csv(out / "coefficients.csv").query("fit == 'full'")
panels = {
    **({"previous_outcomecorrect": ("Previous correct vs incorrect", "previous_outcome[t−1]"),
        "previous_outcomeabort": ("Previous abort vs incorrect", "previous_outcome[t−1]")}
       if factor else {"previous_reward": ("Previous reward", "success[t−1] == 1"),
                       "previous_abort": ("Previous abort", "abort_event[t−1] == 3")}),
    "previous_LED_experienced": ("Previous light exposure", "previous_LED_experienced"),
    "intended_fix": ("Stimulus onset", "intended_fix[t]  ·  per second"),
    "(Intercept)": ("Intercept", "reference log odds"),
    "gap": ("LED-free gap" if factor else "LED not experienced since last trial", "LED_free_gap_s[t]  ·  per second after light"),
}
if assignment:
    panels["LED_trial"] = ("Current LED assignment", "LED_trial[t]  ·  ON vs OFF")
elif not args.no_current_led:
    panels["current_LED_experienced"] = ("Current light exposure", "current_LED_experienced")
if args.interactions:
    panels.update({
        "previous_outcomecorrect:LED_trial": ("Correct × LED assignment", "Previous correct vs incorrect  ·  ON minus OFF"),
        "previous_outcomeabort:LED_trial": ("Abort × LED assignment", "Previous abort vs incorrect  ·  ON minus OFF"),
        "previous_LED_experienced:LED_trial": ("Previous light × assignment", "Previous in-port light  ·  ON minus OFF"),
    })
    if args.interactions == "history_and_gap":
        panels["gap:LED_trial"] = ("Gap × LED assignment", "LED-free gap slope  ·  ON minus OFF")
assert set(data.term) == set(panels)
colors = ["#20639B", "#A95220", "#147461"]
data["half_ci"] = NormalDist().inv_cdf(.975) * data.se

# %% Match the earlier plot's panel order, error bars, colors and significance labels.
fig, axes = plt.subplots((len(panels) + 2) // 3, 3, figsize=(14, 10.1))
fig.subplots_adjust(left=.085, right=.985, bottom=.125, top=.84, wspace=.51, hspace=.88)
if factor:
    scores = pd.read_csv(out / "test_auroc.csv").sort_values("session_type")
    score_col = "test_auroc" if assignment or args.no_current_led else "with_gap_and_current_exposure"
    title_scores = "     ".join(f"Type {st}: {score:.4f}" for st, score in zip(scores.session_type, scores[score_col]))
    fig.set_size_inches(16, 8.2 if args.no_current_led else 10.1)
    fig.subplots_adjust(left=.12, right=.98, top=.80, wspace=.80)
    current_label = "current LED assignment" if assignment else "current light exposure"
    heading = "Abort GLMM with previous outcome, LED-free gap and " + current_label
    if args.no_current_led:
        heading = "Abort GLMM without current LED assignment"
    if args.interactions:
        fig.set_size_inches(16, 13)
        heading = "Abort GLMM with current LED assignment × trial history"
        if args.interactions == "history_and_gap":
            heading += " and assignment × gap"
    fig.suptitle(heading + "\n"
                 + "5-fold test AUROC     " + title_scores, x=.035, y=.975, ha="left",
                 fontsize=21, weight="bold", color="#182d40", linespacing=1.5)
    if args.no_current_led:
        fig.subplots_adjust(top=.74, bottom=.15)
    fig.text(.035, .84 if args.no_current_led else .86, "Six rats   ·   50/50 subsampled outcomes   ·   Previous outcome reference: incorrect   ·   β in log odds of abort",
             fontsize=14)
else:
    fig.text(.04, .951, "Baseline + LED-free gap + current light exposure",
             fontsize=24, weight="bold", color="#182d40")
    fig.text(.04, .906, "Abort GLMM   ·   Six rats   ·   50/50 subsampled outcomes   ·   Includes intended_fix[t]", fontsize=14)
for ax, (term, (label, column)) in zip(axes.flat, panels.items()):
    rows = data[data.term == term].sort_values("session_type")
    assert rows.session_type.tolist() == [7, 8, 9]
    lo = min(0., (rows.beta - rows.half_ci).min())
    hi = max(0., (rows.beta + rows.half_ci).max())
    pad = (hi - lo) * .075
    ax.set_xlim(lo - pad, hi + pad)
    ax.axvline(0, color="#777", lw=1, ls="--")
    ticks = []
    for y, (row, color) in enumerate(zip(rows.itertuples(), colors)):
        mark = "***" if row.p < .001 else "**" if row.p < .01 else "*" if row.p < .05 else "ns"
        if factor:
            ticks.append(f"Type {row.session_type}   {row.beta:+.4f}  {mark}")
        else:
            ticks.append(f"Type {row.session_type}  {mark}")
        ax.errorbar(row.beta, y, xerr=row.half_ci, fmt="o", color=color, ms=7, lw=2, capsize=4)
    ax.set_yticks(range(3), ticks)
    ax.set_ylim(2.55, -.55)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_title(label, loc="left", fontsize=12 if term == "gap" else 15, weight="bold", pad=23)
    ax.text(0, 1.05, column, transform=ax.transAxes, fontsize=10, color="#415769")
for ax in axes.flat[len(panels):]:
    ax.set_visible(False)
fig.text(.04, .058, "Dots show β (log odds of abort). Bars show 95% Wald confidence intervals. Each predictor has its own x-axis.", fontsize=13)
fig.text(.04, .025, "Two-sided Wald tests    * p < 0.05     ** p < 0.01     *** p < 0.001     ns = p ≥ 0.05   ·   Unadjusted for multiple tests", fontsize=12)
fig.savefig(out / "coefficients.png", dpi=170)
plt.close(fig)
