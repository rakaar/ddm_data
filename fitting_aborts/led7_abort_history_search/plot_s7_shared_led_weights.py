# %%
"""Show each shared slope once and period-specific effects separately."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parent / "results/s7_shared_led_weights"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--all-shared-weights", action="store_true")
all_shared = parser.parse_args().all_shared_weights
model = "shared_onset_fix"
title = "Shared LED weights"
if all_shared:
    out = out.with_name("s7_all_shared_weights")
    model = "all_shared_fix"
    title = "Shared predictor weights"

score = pd.read_csv(out / "comparison.csv").set_index("model").loc[model]
weights = pd.read_csv(out / "coefficients_0.600.csv").set_index(["term", "period"])
labels = {
    "early_onset_light": "Light started · LED_onset_wrt_fix < 0.288 s",
    "late_onset_light": "Light started · LED_onset_wrt_fix ≥ 0.288 s",
    "previous_correct": "Previous correct vs incorrect",
    "previous_abort": "Previous abort vs incorrect",
    "previous_light": "Previous in-port light",
    "fix_s": "Intended fixation (per second)",
    "(Intercept)": "Intercept",
}
groups = {"shared": ("Both periods", "#165F54", 0, 1.09),
          "early": ("Before 0.600 s", "#20639B", -.15, 1.40),
          "late": ("From 0.600 s", "#A95220", .15, 1.72)}

# %% Coefficient plot
fig = plt.figure(figsize=(14, 6.7))
ax = fig.add_axes([.32, .19, .37, .57])
fig.text(.032,.925,f"Type 7   ·   {title}   ·   Five-fold test AUROC {score.auroc:.4f}",
         fontsize=21, weight="bold", color="#182d40")
fig.text(.032,.855,"Abort periods split at 0.600 s from fixation start. Each LED term switches on at the trial’s own light onset.",
         fontsize=13)
for title, color, shift, column in groups.values():
    ax.text(column, 1.05, title, transform=ax.transAxes, ha="center", color=color, weight="bold")
for y, term in enumerate(labels):
    shared = term != "(Intercept)" if all_shared else term in ("early_onset_light", "late_onset_light")
    if shared:
        pd.testing.assert_series_equal(weights.loc[term, "early"], weights.loc[term, "late"], check_names=False)
    for period in (["shared"] if shared else ["early", "late"]):
        title, color, shift, column = groups[period]
        est = weights.loc[term, "early" if shared else period]
        ax.errorbar(est.beta, y+shift, xerr=[[est.beta-est.lower],[est.upper-est.beta]],
                    fmt="o", capsize=3.5, color=color, lw=1.8)
        ax.text(column, y, f"{est.beta:+.3f}", transform=ax.get_yaxis_transform(), ha="center", va="center", color=color)
ax.set_yticks(range(len(labels)), labels.values(), fontsize=11)
ax.tick_params(axis="y", length=0, pad=12)
ax.set_ylim(len(labels)-.5,-.5)
ax.axvline(0,color="#777",ls="--",lw=1,zorder=0)
ax.set_xlabel("Fitted coefficient (log-rate scale)")
ax.spines[["top","right","left"]].set_visible(False)
fig.text(.032,.072,"Full-data coefficients with 95% Wald intervals. Random intercepts for rat and session within rat.",fontsize=11)
fig.text(.032,.034,"Intercepts use intended_fix = 0.600 s as the reference. AUROC compares held-out trials at the same elapsed time.",fontsize=11)
fig.savefig(out / "all_factor_weights.png", dpi=170)
plt.close(fig)
