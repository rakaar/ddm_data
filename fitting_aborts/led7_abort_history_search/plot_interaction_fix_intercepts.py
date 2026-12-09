# %%
"""Compare one and two intercepts with intended_fix and shared LED × history terms."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = Path(__file__).resolve().parent / "results"
parser = argparse.ArgumentParser(description=__doc__)
gaps = parser.add_mutually_exclusive_group()
gaps.add_argument("--led-gap", action="store_true")
gaps.add_argument("--completed-gap", action="store_true")
args = parser.parse_args()
with_gap = args.led_gap or args.completed_gap
suffix = "interaction_fix_intercepts_gap" if with_gap else "interaction_fix_intercepts"
if args.completed_gap:
    suffix = "interaction_fix_intercepts_completed_gap"
out = root / suffix
out.mkdir(exist_ok=True)
terms = {"fix_s": "intended_fix (per second)", "(Intercept)": "Intercept", "late_intercept": "Late intercept",
         "early_onset_light": "LED onset < 0.288 s", "late_onset_light": "LED onset ≥ 0.288 s",
         "previous_correct": "Previous correct vs incorrect", "previous_abort": "Previous abort vs incorrect",
         "previous_light": "Previous in-port light"}
if with_gap:
    terms["gap_s"] = "LED-free gap (per second)"
for led, onset in [("early_onset_light","Early LED"), ("late_onset_light","Late LED")]:
    for history, name in [("previous_correct","previous correct"), ("previous_abort","previous abort"),
                          ("previous_light","previous in-port light")]:
        terms[f"{led}:{history}"] = f"{onset} × {name}"
models = ["one_fix_interactions", "two_fix_interactions"]
fig, axes = plt.subplots(3, 2, figsize=(16, 15), sharex=True)
fig.subplots_adjust(left=.16,right=.94,top=.92,bottom=.064,hspace=.32,wspace=.72)
if with_gap:
    fig.subplots_adjust(top=.90, bottom=.086)
title = "Intended fixation and the baseline abort rate"
subtitle = "Identical predictors in both columns. The two-intercept model changes baseline at 0.600 s from fixation start."
if args.led_gap:
    title = "Abort hazard with a scheduled or imputed LED gap"
    subtitle = "After previous light, the gap ends at scheduled LED onset on ON trials and at the training median fixation duration on OFF trials."
elif args.completed_gap:
    title = "Abort hazard with the completed LED-free gap"
    subtitle = "After previous light, the gap ends at current LED onset or port exit, whichever comes first. On OFF trials it ends at exit."
fig.text(.035,.966,title,fontsize=23,weight="bold",color="#182d40")
fig.text(.035,.939,subtitle,fontsize=13)
comparisons = []
for axrow,t in zip(axes,(7,8,9)):
    path = root / f"s{t}_{suffix}"
    old = root / f"s{t}_led_history_interactions"
    pd.testing.assert_frame_equal(pd.read_csv(old/"risk_counts.csv"),pd.read_csv(path/"risk_counts.csv"))
    scores = pd.read_csv(path/"comparison.csv").set_index("model")
    co = pd.read_csv(path/"coefficients_0.600.csv")
    f = pd.read_csv(path/"fold_auroc.csv")
    ref = pd.read_csv(old/"fold_auroc.csv").set_index("fold")
    prev = pd.read_csv(old/"coefficients_0.600.csv").query("term == '(Intercept)'").set_index("period")
    row = dict(session_type=t, early_no_fix=prev.at["early","beta"], late_no_fix=prev.at["late","beta"])
    if with_gap:
        baseline = root / f"s{t}_interaction_fix_intercepts"
        base_scores = pd.read_csv(baseline/"comparison.csv").set_index("model")
        base_folds = pd.read_csv(baseline/"fold_auroc.csv")
    for col,(model,ax) in enumerate(zip(models,axrow)):
        g = f[f.model==model].set_index("fold")
        assert len(g)==5 and g.scored_events.equals(ref.scored_events)
        auc = scores.at[model,"auroc"]
        np.testing.assert_allclose(auc,np.average(g.auc,weights=g.scored_events))
        selected = co[co.model==model]
        data, late = [selected[selected.period==phase].set_index("term")[["beta","lower","upper"]]
                      for phase in ["early","late"]]
        pd.testing.assert_frame_equal(data.drop("(Intercept)"),late.drop("(Intercept)"))
        if col:
            data.loc["late_intercept"] = late.loc["(Intercept)"]
            row.update(early_with_fix=data.at["(Intercept)","beta"],late_with_fix=data.at["late_intercept","beta"])
        else:
            assert data.at["(Intercept)","beta"] == late.at["(Intercept)","beta"]
        assert set(data.index) == (set(terms) if col else set(terms)-{"late_intercept"})
        n = col+1
        row[f"auc_{n}"] = auc
        row[f"fix_beta_{n}"] = data.at["fix_s","beta"]
        if with_gap:
            matched = base_folds[base_folds.model == model].set_index("fold")
            pd.testing.assert_series_equal(g.scored_events, matched.scored_events)
            row[f"auc_no_gap_{n}"] = base_scores.at[model, "auroc"]
            row[f"gap_beta_{n}"] = data.at["gap_s","beta"]
            row[f"gap_lower_{n}"] = data.at["gap_s","lower"]
            row[f"gap_upper_{n}"] = data.at["gap_s","upper"]
        ax.set_title(f"Type {t}   ·   {['One intercept','Two intercepts'][col]}   ·   Test AUROC {auc:.4f}",
                     loc="left",fontsize=13,pad=8)
        ax.axvline(0,color="#999",lw=1,ls="--")
        positions, labels, weights = [], [], []
        for y,(term,label) in enumerate(terms.items()):
            if term not in data.index:
                continue
            r=data.loc[term]
            highlight=term in ("fix_s","(Intercept)","late_intercept","gap_s")
            weight="bold" if highlight else "normal"
            color={"early_onset_light":"#17689C","late_onset_light":"#B3521C"}.get(term.split(":")[0],"#334455")
            ax.errorbar(r.beta,y,xerr=[[r.beta-r.lower],[r.upper-r.beta]],fmt="o",capsize=3,color=color,ms=4.5)
            ax.text(1.03,y,f"{r.beta:+.3f}",transform=ax.get_yaxis_transform(),va="center",weight=weight,color=color,fontsize=10)
            positions.append(y)
            weights.append(weight)
            labels.append("Early intercept" if col and term=="(Intercept)" else label)
        ax.set_yticks(positions,labels,fontsize=10)
        for tick,weight in zip(ax.get_yticklabels(),weights):
            tick.set_weight(weight)
        ax.set_ylim(len(terms)-.5,-.5)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=6)
    comparisons.append(row)
for ax in axes[-1]:
    ax.set_xlabel("Fitted coefficient (log-rate scale)")
fig.text(.035,.018,"Five-fold time-matched test AUROC. Full-data estimates with 95% Wald intervals. Intercepts evaluated at intended_fix = 0.600 s. Random intercepts for rat and session within rat.",fontsize=10)
if args.completed_gap:
    fig.text(.035,.035,"Retrospective comparison. The gap can include the current abort time. The gap term is zero when the previous trial had no in-port light.",fontsize=10)
elif with_gap:
    fig.text(.035,.035,"The gap stays fixed within each trial. Only the two-intercept model allows a baseline change at 0.600 s of elapsed fixation.",fontsize=10)
pd.DataFrame(comparisons).to_csv(out/"comparison.csv",index=False)
fig.savefig(out/"coefficients_3x2.png",dpi=170)
plt.close(fig)
print(pd.DataFrame(comparisons).round(4).to_string(index=False))
