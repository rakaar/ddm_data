# %%
"""Type-7 hazard weights and AUROCs, using the saved 0.288 and 0.600 s fits."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import pandas as pd

# %% Inputs and figure settings
out = Path(__file__).resolve().parent / "results/s7_two_bin_cutoffs"
scores = pd.read_csv(out / "comparison.csv").set_index(["cutoff", "model"])
cuts = [0.288, 0.600]
models = {"separate_history": "Without intended_fix", "shared_fix": "Shared intended_fix slope",
          "separate_fix": "Separate intended_fix slopes"}
weights = pd.concat(pd.read_csv(out / f"coefficients_{cut:.3f}.csv").assign(cutoff=cut) for cut in cuts)
weights = weights.set_index(["cutoff", "model", "term", "period"])
colors = {"early": "#20639B", "late": "#A95220"}
navy = "#182d40"

# %% Same dot-and-interval style as the type-8 plot
def draw_weights(ax, model, term, cutoffs):
    ticks, labels = [], []
    ax.axvline(0, color="#888", lw=1, ls="--")
    for group, cut in enumerate(cutoffs):
        for i, (phase, color) in enumerate(colors.items()):
            row = weights.loc[cut, model, term, phase]
            y = group * 2.8 + i
            ax.errorbar(row.beta, y, xerr=[[row.beta-row.lower], [row.upper-row.beta]],
                        fmt="o", color=color, capsize=4, lw=2)
            ticks.append(y)
            prefix = f"{cut:.3f} s   " if len(cutoffs) > 1 else ""
            labels.append(f"{prefix}{phase.title()}  {row.beta:+.3f}")
    ax.set_yticks(ticks, labels)
    ax.set_ylim(ticks[-1] + .6, -.6)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)

fig, axes = plt.subplots(3, 2, figsize=(14, 8.5), sharex=True)
fig.subplots_adjust(left=.18, right=.97, top=.78, bottom=.13, hspace=.94, wspace=.55)
fig.text(.035,.94,"Type 7   ·   Early and late LED weights",fontsize=23,weight="bold",color=navy)
fig.text(.035,.89,"Cutoffs measured from fixation start. Light switches at each ON trial’s own LED_onset_wrt_fix.",fontsize=13)
for col, cut in enumerate(cuts):
    axes[0,col].text(0,1.44,f"{cut:.3f} s cutoff",transform=axes[0,col].transAxes,
                     fontsize=17,weight="bold",color=navy)
    for row, (model, label) in enumerate(models.items()):
        ax = axes[row,col]
        draw_weights(ax, model, "light", [cut])
        ax.set_title(f"{label}   ·   AUROC {scores.loc[(cut,model), 'auroc']:.4f}",
                     loc="left",fontsize=11,weight="bold",pad=6)
        ax.tick_params(labelbottom=True)
fig.text(.035,.046,"Dots show LED coefficients (log hazard ratios) with 95% Wald intervals. AUROC is five-fold, held out and time-matched.",fontsize=11)
fig.savefig(out / "early_late_LED_weights.png", dpi=170)
plt.close(fig)

# %% Full model with separate early and late slopes, one panel per predictor as in type 8
model = "separate_fix"
panels = {"(Intercept)": "Baseline at 0.6 s intended fixation", "light": "LED has started",
          "previous_correct": "Previous correct vs incorrect", "previous_abort": "Previous abort vs incorrect",
          "previous_light": "Previous in-port light", "fix_s": "Intended fixation (per second)"}
fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
fig.subplots_adjust(left=.12, right=.98, bottom=.13, top=.77, wspace=.95, hspace=.68)
fig.text(.03,.935,"Type 7   ·   Early and late fixation-abort rates",fontsize=23,weight="bold",color=navy)
fig.text(.03,.875,"Separate early and late weights for all predictors     |     Five-fold time-matched test AUROC     " +
         "      ".join(f"{cut:.3f} s cutoff  {scores.loc[(cut,model),'auroc']:.4f}" for cut in cuts), fontsize=14)
for ax, (term, title) in zip(axes.flat, panels.items()):
    draw_weights(ax, model, term, cuts)
    ax.set_title(title,loc="left",fontsize=13,weight="bold",pad=10)
fig.text(.03,.048,"Cutoffs measured from fixation start. Dots show full-data coefficients on the log-rate scale with 95% Wald intervals.",fontsize=12)
fig.savefig(out / "early_late_all_weights.png", dpi=170)
plt.close(fig)

# %% Single-cutoff view of the full model
cut = 0.288
fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.7))
fig.subplots_adjust(left=.105, right=.97, top=.76, bottom=.16, wspace=.55, hspace=.70)
fig.text(.032, .925, "Type 7   ·   Early and late fixation-abort rates", fontsize=23,
         weight="bold", color=navy)
fig.text(.032, .85, f"{cut:.3f} s from fixation start     ·     Separate intended_fix slopes"
         f"     ·     Five-fold time-matched test AUROC  {scores.loc[(cut, model), 'auroc']:.4f}",
         fontsize=14)
for ax, (term, title) in zip(axes.flat, panels.items()):
    draw_weights(ax, model, term, [cut])
    ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=10)
fig.text(.032, .05, "Dots show full-data coefficients on the log-rate scale. Bars show 95% Wald confidence intervals.",
         fontsize=12)
fig.savefig(out / "early_late_all_weights_0.288.png", dpi=170)
plt.close(fig)
