# %%
"""Show held-out rankings and observed abort rates across the completed gap."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# %% Save the numeric results used in both panels before drawing.
out=Path(__file__).resolve().parent/"results/completed_gap_audit"
inputs=[]; scores=[]; coeffs=[]; quartiles=[]
for t in (7,8,9):
    p=out/f"s{t}"
    inputs.append(pd.read_csv(p/"input_audit.csv"))
    scores.append(pd.read_csv(p/"scores.csv").assign(session_type=t))
    coeffs.append(pd.read_csv(p/"coefs.csv").query("fold==0").assign(session_type=t))
    quartiles.append(pd.read_csv(p/"raw_quartiles.csv"))
inputs=pd.concat(inputs)
scores=pd.concat(scores)
coeffs=pd.concat(coeffs)
quartiles=pd.concat(quartiles)
scores.to_csv(out/"heldout_scores.csv",index=False)
coeffs.to_csv(out/"refit_coefficients.csv",index=False)
quartiles.to_csv(out/"raw_quartiles.csv",index=False)
inputs.to_csv(out/"input_checks.csv",index=False)

# %% Each dot on the top row represents one quarter of trials with previous light.
fig,axes=plt.subplots(2,3,figsize=(12.8,7.8),sharey="row")
fig.subplots_adjust(left=.085,right=.98,top=.82,bottom=.15,hspace=.48,wspace=.18)
fig.text(.032,.967,"Does the LED-free gap behave like one straight line?",size=21,weight="bold",va="top")
fig.text(.032,.908,"Upper panels show observed abort rates after previous in-port light. Lower panels compare models on the same five held-out folds.",size=11)
models=["no_gap","linear","curved","entry_curved"]
labels=["No gap","Linear\ncompleted","Curved\ncompleted","Curved\nto entry"]
for j,t in enumerate((7,8,9)):
    ax=axes[0,j]
    for group,color,marker in [("ON","#aa4918","o"),("OFF","#245f89","s")]:
        d=quartiles.query("session_type==@t and current_assignment==@group")
        ax.plot(d.median_s,d.aborts_per_s,color=color,marker=marker,ms=5,label=f"Current LED {group}")
    ax.set(title=f"Session type {t}",xlabel="Completed gap (s)",xlim=(0,22),xticks=[0,5,10,15,20])
    ax=axes[1,j]
    s=scores[scores.session_type==t].set_index("model").loc[models,"auroc"]
    for i,(v,c) in enumerate(zip(s,["#75818c","#806a5e","#a75224","#167762"])):
        ax.plot(i,v,"o",color=c,ms=7)
        ax.text(i,v+.0025,f"{v:.4f}",ha="center",size=8,color=c)
    ax.axhline(s.iloc[0],color="#8c959b",ls=":",lw=1)
    ax.set(xticks=range(4),xticklabels=labels,xlim=(-.48,3.55))
    ax.tick_params(axis="x",labelsize=9)
    for a in axes[:,j]:
        a.spines[["top","right"]].set_visible(False)
        a.grid(axis="y",alpha=.16)
axes[0,0].set_ylabel("Aborts per second at risk")
axes[0,0].legend(frameon=False,fontsize=9)
axes[1,0].set_ylabel("Time-matched test AUROC")
axes[1,0].set_ylim(scores[scores.model.isin(models)].auroc.min()-.008,
                   scores[scores.model.isin(models)].auroc.max()+.012)
fig.text(.032,.058,"Each top-row point is plotted at the median gap of a quartile within LED assignment. Curved fits use two training-set tertiles as knots.",size=10)
fig.text(.032,.03,"The completed gap can contain the abort time. The entry gap stops at the current center poke. Both are zero-coded when previous light was absent.",size=10)
fig.savefig(out/"gap_audit.png",dpi=165)
plt.close(fig)
