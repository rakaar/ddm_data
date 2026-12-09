# %%
"""Compare type 7, 8, and 9 two-intercept fits after removing the intended fixation predictor."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent / "results"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--led-history-interactions", action="store_true")
interactions = parser.parse_args().led_history_interactions
baseline, model = (("two_intercepts_no_fix", "led_history_interactions") if interactions else
                   ("all_shared_weights", "two_intercepts_no_fix"))
score_cols = ("no_interactions", "with_interactions") if interactions else ("with_fix","without_fix")
out = root / model
out.mkdir(exist_ok=True)
terms = {"early_onset_light": "LED onset < 0.288 s", "late_onset_light": "LED onset ≥ 0.288 s",
         "previous_correct": "Previous correct vs incorrect", "previous_abort": "Previous abort vs incorrect",
         "previous_light": "Previous in-port light", "(Intercept)": "Intercept before 0.600 s",
         "late_intercept": "Intercept from 0.600 s"}
if interactions:
    for led, group in [("early_onset_light","Early LED"), ("late_onset_light","Late LED")]:
        for history, label in [("previous_correct","previous correct"), ("previous_abort","previous abort"),
                               ("previous_light","previous in-port light")]:
            terms[f"{led}:{history}"] = f"{group} × {label}"
rows, comparisons = [], []
for t in (7, 8, 9):
    old, new = root / f"s{t}_{baseline}", root / f"s{t}_{model}"
    pd.testing.assert_frame_equal(pd.read_csv(old / "risk_counts.csv"), pd.read_csv(new / "risk_counts.csv"))
    folds = []
    auc = []
    for path in (old, new):
        f = pd.read_csv(path / "fold_auroc.csv").set_index("fold").sort_index()
        folds.append(f)
        summary = pd.read_csv(path / "comparison.csv").iloc[0]
        np.testing.assert_allclose(summary.auroc, np.average(f.auc, weights=f.get("scored_events", f.events)))
        auc.append(summary.auroc)
    counts = [f.get("scored_events", f.events) for f in folds]
    assert len(folds[0]) == 5 and counts[0].equals(counts[1])
    comparisons.append(dict(session_type=t, **dict(zip(score_cols, auc)),
                            folds_improved=int((folds[1].auc > folds[0].auc).sum())))
    c = pd.read_csv(new / "coefficients_0.600.csv")
    early, late = [c.query("period == @period").set_index("term")[["beta","lower","upper"]]
                   for period in ("early","late")]
    pd.testing.assert_frame_equal(early.drop("(Intercept)"), late.drop("(Intercept)"))
    early.loc["late_intercept"] = late.loc["(Intercept)"]
    assert set(terms) == set(early.index)
    rows.append(early.loc[list(terms)].assign(session_type=t))

# %% Save the paired score table and a stacked coefficient figure.
scores = pd.DataFrame(comparisons).set_index("session_type")
scores.to_csv(out / "auroc.csv")
fig, axes = plt.subplots(3, 1, figsize=(10, 15 if interactions else 10.6), sharex=True)
fig.subplots_adjust(left=.30,right=.85,bottom=.092,top=.89,hspace=.51)
fig.text(.045,.956,"Abort hazard with LED × history interactions" if interactions else "Abort hazard without intended_fix as a predictor",fontsize=21,weight="bold",color="#182d40")
fig.text(.045,.93,"All six interactions apply before and after 0.600 s. Only the intercept changes." if interactions else "Two intercepts at 0.600 s from fixation start. All five predictor weights are shared.",fontsize=12)
for ax, data in zip(axes, rows):
    t = data.session_type.iloc[0]
    ax.set_title(f"Session type {t}    ·    Five-fold test AUROC {scores.at[t,score_cols[1]]:.4f}",
                 loc="left", fontsize=13, weight="bold", pad=10)
    ax.axvline(0,color="#999",lw=1,ls="--")
    ax.set_yticks(range(len(terms)),terms.values())
    for y, (term,r) in enumerate(data.iterrows()):
        color = {"early_onset_light":"#17689C","late_onset_light":"#B3521C"}.get(term.split(":")[0],"#415665")
        ax.errorbar(r.beta,y,xerr=[[r.beta-r.lower],[r.upper-r.beta]],fmt="o",color=color,capsize=3)
        ax.get_yticklabels()[y].set_color(color)
        ax.text(1.07,y,f"{r.beta:+.3f}",transform=ax.get_yaxis_transform(),ha="center",va="center",color=color)
    ax.set_ylim(len(terms)-.5,-.5)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0,pad=10)
axes[-1].set_xlabel("Fitted coefficient (log-rate scale)")
fig.text(.045,.023,"95% Wald intervals from full-data fits. Random intercepts for rat and session within rat. AUROC is time-matched.",fontsize=10)
fig.savefig(out / "stacked_weights.png",dpi=170)
plt.close(fig)
print(scores)
