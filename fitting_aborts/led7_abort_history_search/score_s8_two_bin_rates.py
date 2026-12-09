# %%
"""Score held-out hazard predictions at matched elapsed times and plot early/late weights."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from incident_auc import incident_auc
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent / "results/s8_two_bin_rates"
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--with-intended-fix",action="store_true")
with_fix=parser.parse_args().with_intended_fix
if with_fix:
    out=out.with_name("s8_two_bin_intended_fix")
d = pd.read_csv(out/"heldout_rates.csv.gz")
models = ["separate_history","shared_fix","separate_fix"] if with_fix else ["no_history","shared_history","separate_history"]

# %% Average concordance over held-out aborts and score event times and censored waits.
scores = []
fold_scores = []
for m in models:
    auc = np.full(len(d),np.nan)
    for k,g in d.groupby("fold"):
        # Round log rates only to treat numerically identical predictions as ties.
        _,rank=np.unique(np.log(g[m]).round(10),return_inverse=True)
        auc[g.index]=incident_auc(g.start.to_numpy(),g.stop.to_numpy(),rank+1,g.event.to_numpy())
        fold_scores.append(dict(fold=k,model=m,events=int(g.event.sum()),auc=np.nanmean(auc[g.index])))
    ll = d.event*np.log(d[m])-d.seconds*d[m]
    for phase,rows in [("all",d),("early",d[d.late==0]),("late",d[d.late==1])]:
        idx=rows.index
        scores.append(dict(model=m,period=phase,events=int(rows.event.sum()),scored_events=int(np.isfinite(auc[idx]).sum()),
                           time_matched_auc=np.nanmean(auc[idx]),log_likelihood=ll.loc[idx].sum(),
                           risk_seconds=rows.seconds.sum()))
pd.DataFrame(scores).to_csv(out/"validation.csv",index=False)
if with_fix:
    pd.DataFrame(fold_scores).to_csv(out/"fold_auroc.csv",index=False)
print(pd.DataFrame(scores).to_string(index=False))
co = pd.read_csv(out/("separate_fix_coefficients.csv" if with_fix else "coefficients.csv"))
print(co.to_string(index=False))

# %% One panel per factor, shared scale for the two waiting periods in each panel.
panels={"(Intercept)":"Baseline log rate","light":"LED has started","previous_correct":"Previous correct vs incorrect",
        "previous_abort":"Previous abort vs incorrect","previous_light":"Previous in-port light"}
if with_fix:
    panels["fix_s"]="Intended fixation (per second)"
    panels["(Intercept)"]="Baseline (0.6 s intended fixation)"
fig,axes=plt.subplots(2,3,figsize=(14,7.5))
fig.subplots_adjust(left=.095,right=.98,bottom=.15,top=.75,wspace=.61,hspace=.95)
title="Type 8   ·   Early and late fixation-abort rates"
if with_fix:
    title+=" with intended fixation"
fig.text(.032,.93,title,fontsize=23,weight="bold",color="#182d40")
vals=[r["time_matched_auc"] for r in scores if r["period"]=="all"]
labels=["No fixation predictor","Shared slope","Separate slopes"] if with_fix else ["No history","Shared history","Separate history"]
fig.text(.032,.856,"Five-fold time-matched AUROC     "+"      ".join(f"{label}  {v:.4f}" for label,v in zip(labels,vals)),fontsize=15)
for ax,(term,title) in zip(axes.flat,panels.items()):
    rows=co[co.term==term].set_index("period")
    ax.axvline(0,color="#777",lw=1,ls="--")
    ticks=[]
    for y,(phase,color) in enumerate([("early","#20639B"),("late","#A95220")]):
        r=rows.loc[phase]
        ticks.append(f"{phase.title()}  {r.beta:+.3f}")
        ax.errorbar(r.beta,y,xerr=[[r.beta-r.lower],[r.upper-r.beta]],fmt="o",color=color,capsize=4,lw=2)
    ax.set_yticks([0,1],ticks)
    ax.set_ylim(1.6,-.6)
    ax.set_title(title,loc="left",fontsize=13,weight="bold",pad=18)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
if len(panels)<axes.size:
    axes.flat[-1].set_visible(False)
fig.text(.032,.062,"Early < 0.6 s   ·   Late ≥ 0.6 s   ·   Full-data estimates and 95% Wald intervals   ·   Effects in log rate ratios",fontsize=12)
fig.savefig(out/"early_late_weights.png",dpi=170)
plt.close(fig)
