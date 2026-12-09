# %%
"""Compare LED log hazard ratios with a fixed abort cutoff and two LED-onset groups."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

out = Path(__file__).resolve().parent / "results/s7_split_led_onset"
results = pd.read_csv(out / "comparison.csv").set_index("model")
weights = pd.read_csv(out / "coefficients_0.600.csv").set_index(["model", "term", "period"])
fig, axes = plt.subplots(1, 2, sharex=True, figsize=(11, 4.7))
fig.subplots_adjust(left=.215, right=.97, top=.68, bottom=.22, wspace=.28)
fig.text(.032,.91,"Type 7   ·   LED weights by onset time",weight="bold",fontsize=21,color="#182d40")
fig.text(.032,.817,f"Five-fold time-matched test AUROC     Pooled LED  {results.loc['separate_fix','auroc']:.4f}"
         f"       Split by LED onset  {results.loc['split_onset_fix','auroc']:.4f}",fontsize=13)
terms = [("separate_fix","light"), ("split_onset_fix","early_onset_light"), ("split_onset_fix","late_onset_light")]
for ax, phase, title in zip(axes, ["early","late"], ["Abort before 0.600 s","Abort from 0.600 s"]):
    ax.axvline(0, color="#888", linestyle="--", linewidth=1)
    for y, (model, term) in enumerate(terms):
        row = weights.loc[model, term, phase]
        ax.errorbar(row.beta, y, xerr=[[row.beta-row.lower],[row.upper-row.beta]], fmt="o",
                    capsize=4, color=["#526475","#20639B","#A95220"][y], lw=2)
        ax.annotate(f"{row.beta:+.3f}", (row.beta, y), xytext=(0,8), textcoords="offset points", ha="center")
    ax.set_ylim(2.5,-.58)
    ax.set_title(title, fontsize=14, weight="bold", loc="left")
    ax.set_yticks(range(3), ["All onsets pooled", "LED onset < 0.288 s", "LED onset ≥ 0.288 s"]
                  if phase=="early" else [""]*3)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
fig.text(.032,.071,"Times from fixation start. Dots show log hazard ratios relative to no light yet. Bars show 95% Wald intervals.",fontsize=11)
fig.savefig(out / "led_weights.png", dpi=170)
plt.close(fig)

# %% All fixed effects of the split-onset model
model = "split_onset_fix"
labels = {
    "early_onset_light": "Light started · LED_onset_wrt_fix < 0.288 s",
    "late_onset_light": "Light started · LED_onset_wrt_fix ≥ 0.288 s",
    "previous_correct": "Previous correct vs incorrect",
    "previous_abort": "Previous abort vs incorrect",
    "previous_light": "Previous in-port light",
    "fix_s": "Intended fixation (per second)",
    "(Intercept)": "Intercept",
}
fig = plt.figure(figsize=(12, 6.6))
ax = fig.add_axes([.37, .19, .40, .59])
fig.text(.035,.917,"Type 7   ·   Fixation-abort hazard by LED onset",fontsize=22,weight="bold",color="#182d40")
fig.text(.035,.852,f"Five-fold time-matched test AUROC  {results.loc[model,'auroc']:.4f}     ·     Times measured from fixation start",fontsize=13)
phases = [("early", "Before 0.600 s", "#20639B", -.15, 1.13),
          ("late", "From 0.600 s", "#A95220", .15, 1.43)]
for phase, label, color, shift, column in phases:
    ax.text(column, 1.02, label, color=color, transform=ax.transAxes, ha="center",
            va="bottom", weight="bold", fontsize=11)
    for y, term in enumerate(labels):
        est = weights.loc[model, term, phase]
        ax.errorbar(est.beta, y+shift, xerr=[[est.beta-est.lower],[est.upper-est.beta]],
                    fmt="o", capsize=3.5, color=color, lw=1.8)
        ax.text(column, y, f"{est.beta:+.3f}", transform=ax.get_yaxis_transform(),
                ha="center", va="center", color=color, fontsize=11)
ax.set_yticks(range(len(labels)), labels.values(), fontsize=11)
ax.tick_params(axis="y", length=0, pad=12)
ax.set_ylim(len(labels)-.5,-.5)
ax.axvline(0,color="#777",ls="--",lw=1,zorder=0)
ax.set_xlabel("Fitted coefficient (log-rate scale)",fontsize=11)
ax.spines[["top","right","left"]].set_visible(False)
fig.text(.035,.076,"Fixed effects with 95% Wald intervals. The model includes random intercepts for rat and for session within rat.",fontsize=11)
fig.text(.035,.034,"Intercepts use intended_fix = 0.600 s as the reference. Each current-light term switches on at the trial’s own LED onset.",fontsize=11)
fig.savefig(out / "all_factor_weights.png",dpi=170)
plt.close(fig)
