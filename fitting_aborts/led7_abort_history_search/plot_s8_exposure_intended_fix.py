# %%
"""Forest plot comparing the type-8 coefficients with and without intended fixation."""
from pathlib import Path
from statistics import NormalDist

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

# %% Full-data coefficients and out-of-fold performance
out = Path(__file__).resolve().parent / "results/s8_exposure_intended_fix_comparison"
co = pd.read_csv(out / "coefficients.csv").query("fit == 'full'").set_index(["model", "term"])
scores = pd.read_csv(out / "test_auroc.csv").set_index("model").test_auroc
models = {"without_intended_fix": ("A", "#216899"), "with_intended_fix": ("B", "#ad5423")}
panels = {
    "previous_outcomecorrect": ("Previous correct vs incorrect", "previous_outcome"),
    "previous_outcomeabort": ("Previous abort vs incorrect", "previous_outcome"),
    "current_LED_experienced": ("Current light exposure", "current_LED_experienced"),
    "intended_fix": ("Intended fixation", "intended_fix  ·  per second"),
    "(Intercept)": ("Intercept", "reference log odds"),
}
expected = {(model, term) for model in models for term in panels} - {("without_intended_fix", "intended_fix")}
assert co.index.is_unique and set(co.index) == expected
assert co.trials.nunique() == 1
half = NormalDist().inv_cdf(.975)

# %% One panel per coefficient, with both models on the same axis.
fig, axes = plt.subplots(2, 3, figsize=(15, 7.8))
fig.subplots_adjust(left=.11, right=.985, bottom=.185, top=.755, wspace=.75, hspace=1.03)
fig.text(.032, .932, "Session type 8   ·   Does intended fixation change the light-exposure weight?",
         fontsize=20, weight="bold", color="#182d40")
fig.text(.032, .871, f"Five-fold test AUROC     A  Without intended_fix  {scores.iloc[0]:.4f}       |       "
                     f"B  With intended_fix  {scores.iloc[1]:.4f}", fontsize=16, weight="bold", color="#182d40")
fig.text(.032, .82, "Six rats   ·   Previous outcome reference: incorrect   ·   Random intercepts for rat and session within rat", fontsize=12)
for ax, (term, (label, column)) in zip(axes.flat, panels.items()):
    xbounds = [0.]
    ticks = []
    for y, (model, (letter, color)) in enumerate(models.items()):
        if (model, term) not in co.index:
            ticks.append(f"{letter}   omitted")
            continue
        row = co.loc[model, term]
        err = half * row.se
        xbounds.extend([row.beta - err, row.beta + err])
        stars = "***" if row.p < .001 else "**" if row.p < .01 else "*" if row.p < .05 else "ns"
        ticks.append(f"{letter}   {row.beta:+.3f}  {stars}")
        ax.errorbar(row.beta, y, xerr=err, fmt="o", color=color, ms=7, lw=2, capsize=4)
    pad = (max(xbounds) - min(xbounds)) * .08
    ax.set_xlim(min(xbounds) - pad, max(xbounds) + pad)
    ax.axvline(0, color="#888", ls="--", lw=1, zorder=0)
    ax.set_yticks([0, 1], ticks)
    ax.set_ylim(1.55, -.55)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.set_title(label, loc="left", fontsize=14, weight="bold", pad=23)
    ax.text(0, 1.05, column, transform=ax.transAxes, fontsize=11, color="#415769")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
axes.flat[-1].set_visible(False)
fig.text(.032, .082, "Dots show fitted β in log odds of abort. Bars show 95% Wald intervals from one balanced refit per model.", fontsize=12)
fig.text(.032, .036, "Two-sided Wald tests of β = 0, unadjusted     * p < 0.05     ** p < 0.01     *** p < 0.001     ns = p ≥ 0.05", fontsize=11)
fig.savefig(out / "coefficients.png", dpi=170)
plt.close(fig)
