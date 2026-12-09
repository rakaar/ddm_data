# %%
"""Plot the shared-slope model for each requested session type on a common scale."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--session-types", nargs="+", type=int, choices=[7, 8, 9], default=[7])
parser.add_argument("--two-intercepts", action="store_true")
args = parser.parse_args()
session_types = args.session_types
folder = "all_shared_weights" if args.two_intercepts else "single_intercept"
title = "Two intercepts" if args.two_intercepts else "One intercept"
root = Path(__file__).resolve().parent / "results"
labels = {"early_onset_light": "Early LED onset  ·  < 0.288 s from fixation", "late_onset_light": "Late LED onset  ·  ≥ 0.288 s from fixation",
          "previous_correct": "Previous correct vs incorrect", "previous_abort": "Previous abort vs incorrect",
          "previous_light": "Previous in-port light", "fix_s": "Intended fixation (per second)", "(Intercept)": "Intercept"}
colors = {"early_onset_light": "#17689C", "late_onset_light": "#B3521C"}

if args.two_intercepts:
    labels["(Intercept)"] = "Intercept before 0.600 s"
    labels["late_intercept"] = "Intercept from 0.600 s"

# %% Compare the same fixed effects and display the full range of their confidence intervals
estimates = {}
for session_type in session_types:
    out = root / f"s{session_type}_{folder}"
    rows = pd.read_csv(out / "coefficients_0.600.csv")
    weights = rows.query("period == 'early'").drop(columns="period").set_index("term")
    late = rows.query("period == 'late'").drop(columns="period").set_index("term")
    if args.two_intercepts:
        pd.testing.assert_frame_equal(weights.drop("(Intercept)"), late.drop("(Intercept)"))
        weights.loc["late_intercept"] = late.loc["(Intercept)"]
    else:
        pd.testing.assert_frame_equal(weights, late)
    estimates[session_type] = weights.loc[list(labels)]

xmin = min(weights.lower.min() for weights in estimates.values())
xmax = max(weights.upper.max() for weights in estimates.values())
pad = .05 * (xmax - xmin)
for session_type, weights in estimates.items():
    out = root / f"s{session_type}_{folder}"
    result = pd.read_csv(out / "comparison.csv").iloc[0]
    fig = plt.figure(figsize=(11.8, 5.85))
    fig.text(.035,.905,f"Type {session_type}   ·   {title}   ·   Five-fold test AUROC {result.auroc:.4f}",
             fontsize=21, weight="bold", color="#182d40")
    subtitle = ("Only the intercept changes at 0.600 s. LED terms switch on at the trial’s own light onset."
                if args.two_intercepts else "LED terms switch on at the trial’s own light onset. All weights apply both before and after 0.600 s.")
    fig.text(.035,.824,subtitle,
             fontsize=11.8)
    ax = fig.add_axes([.32, .20, .49, .53])
    ax.axvline(0, color="#888", linestyle="--", linewidth=1)
    for y, (term, r) in enumerate(weights.iterrows()):
        color = colors.get(term, "#415665")
        ax.errorbar(r.beta, y, xerr=[[r.beta-r.lower],[r.upper-r.beta]], fmt="o", capsize=4, color=color, lw=2)
        ax.text(1.12, y, f"{r.beta:+.3f}", transform=ax.get_yaxis_transform(), va="center", ha="center",
                color=color, weight="bold" if term in colors else "normal")
    ax.text(1.12, 1.055, "Fitted β" if args.two_intercepts else "Shared β", transform=ax.transAxes, ha="center", weight="bold")
    ax.set_yticks(range(len(labels)), labels.values(), fontsize=11)
    for tick, term in zip(ax.get_yticklabels(), labels):
        tick.set_color(colors.get(term, "#263944"))
    ax.tick_params(axis="y", length=0, pad=12)
    ax.set_ylim(len(labels)-.5,-.5)
    ax.set_xlim(xmin-pad,xmax+pad)
    ax.set_xlabel("Fitted coefficient (log-rate scale)")
    ax.spines[["top","right","left"]].set_visible(False)
    fig.text(.035,.052,"Bars show 95% Wald intervals. Random intercepts for rat and session within rat. AUROC is time-matched.",fontsize=11)
    filename = "two_intercept_weights.png" if args.two_intercepts else "all_factor_weights.png"
    fig.savefig(out / filename, dpi=170)
    plt.close(fig)
