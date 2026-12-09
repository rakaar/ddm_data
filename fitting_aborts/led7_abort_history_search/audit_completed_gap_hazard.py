# %%
"""Reconstruct the completed LED gap and compare independent fits on the existing trial folds."""
from pathlib import Path
from tempfile import TemporaryDirectory
import argparse
import os
import subprocess

import numpy as np
import pandas as pd
from incident_auc import incident_auc

# %% Parameters
here = Path(__file__).resolve().parent
repo = here.parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("session_type", type=int, choices=[7,8,9])
parser.add_argument("--history-audit-only",action="store_true")
parser.add_argument("--entry-curve-only",action="store_true")
parser.add_argument("--saved-fits",type=Path,help="Verify the interval design and rescore saved matching fits")
args = parser.parse_args()
st = args.session_type
out = here / f"results/completed_gap_audit/s{st}"
out.mkdir(parents=True, exist_ok=True)
key = ["animal","session","trial"]
ref = here / f"results/s{st}_interaction_fix_intercepts_completed_gap"
models = ["entry_curved"] if args.entry_curve_only else ["no_gap","linear","curved","phase","entry","components","entry_curved"]
prefix = "entry_curve_" if args.entry_curve_only else ""

# %% Join by original trial IDs and reconstruct both ends of the clock.
cols = key+["session_type","abort","led","fold","previous_scored_fold","previous_reward",
            "previous_abort","previous_LED_experienced","LED_free_gap_s"]
d = pd.read_csv(here/"results/pooled_trial_led_gap_glmm/heldout_trials.csv.gz",usecols=cols).query("session_type==@st").copy()
raw = pd.read_csv(repo/f"raw_data/LED7_s{st}.csv",usecols=key+["trial_start","trial_end","time_to_CNP","timed_fix","intended_fix","LED_trial"],float_precision="round_trip")
on = pd.read_csv(repo/f"juan_LED7_csvs_sess_type/outLED7_sess_type_{st}.csv", usecols=key+["LED_onset"],float_precision="round_trip")
raw = raw.merge(on,on=key,validate="one_to_one")
p = raw.copy()
p.trial += 1
d = d.merge(raw,on=key,validate="one_to_one").merge(p,on=key,suffixes=("","_prev"),validate="one_to_one")
d = d.loc[~(d.abort.eq(1)&d.timed_fix.isna())].reset_index(drop=True)
x = d.LED_trial_prev.eq(1) & d.timed_fix_prev.gt(d.LED_onset_prev)
np.testing.assert_array_equal(x,d.previous_LED_experienced)
prev_end = {7:d.timed_fix_prev,8:d.LED_onset_prev+1,9:d.intended_fix_prev+1}[st]
d["entry"] = ((d.trial_end_prev-d.trial_start_prev)*86400 - d.time_to_CNP_prev - prev_end
              + (d.trial_start-d.trial_end_prev)*86400 + d.time_to_CNP).where(x,0.)
d["endpoint"] = np.where(x,np.where(d.led==1,np.minimum(d.timed_fix,d.LED_onset),d.timed_fix),0.)
d["gap"] = d.entry + d.endpoint
np.testing.assert_allclose(d.gap,d.LED_free_gap_s.fillna(0),atol=1e-10,rtol=0)
assert d.gap[x].gt(0).all() and d.gap[~x].eq(0).all()
d["exposed"],d["correct"],d["abort_prev"],d["fix"] = x.astype(int),d.previous_reward,d.previous_abort,d.intended_fix-.6
d["duration"] = np.where(d.abort.eq(1),d.timed_fix,d.intended_fix)

# %% Descriptive rates on previously exposed trials, one trial per row.
bins = []
for gname, g in [("all",d[x]),("OFF",d[x & d.led.eq(0)]),("ON",d[x & d.led.eq(1)])]:
    for q,grp in g.groupby(pd.qcut(g.gap,4,labels=False),sort=True):
        bins.append(dict(session_type=st,current_assignment=gname,quartile=q+1,trials=len(grp),aborts=grp.abort.sum(),
                         seconds=grp.duration.sum(),aborts_per_s=grp.abort.sum()/grp.duration.sum(),
                         abort_percent=100*grp.abort.mean(),gap_min=grp.gap.min(),gap_max=grp.gap.max(),median_s=grp.gap.median()))
pd.DataFrame(bins).to_csv(out/"raw_quartiles.csv",index=False)
d.loc[x].assign(previous_outcome=np.select([d.abort_prev[x].eq(1),d.correct[x].eq(1)],
                 ["abort","correct"],"incorrect")).groupby("previous_outcome").gap.agg(["size","median"]).to_csv(out/"gap_by_previous_outcome.csv")

# Construct intervals independently by sorting the three boundaries within each trial.
end=d.duration.to_numpy()
led_time=np.where(d.led.eq(1),d.LED_onset,np.inf)
bounds=np.sort(np.column_stack([np.zeros(len(d)),np.clip(led_time,0,end),np.minimum(.6,end),end]),axis=1)
start,stop=bounds[:,:-1],bounds[:,1:]
i,j=np.where(stop>start)
cols=key+["fold","previous_scored_fold","exposed","correct","abort_prev","fix","gap","entry","endpoint"]
a=d.loc[i,cols].reset_index(drop=True)
a["start"],a["stop"]=start[i,j],stop[i,j]
a["dt"]=a.stop-a.start
a["late"]=(a.start>=.6).astype(int)
a["early_led"]=((led_time[i]<.288)&(a.start>=led_time[i])).astype(int)
a["later_led"]=((led_time[i]>=.288)&(a.start>=led_time[i])).astype(int)
a["event"]=(d.abort.to_numpy()[i]*(a.stop==end[i])).astype(int)
a["id"]=np.arange(len(a))
np.testing.assert_allclose(np.bincount(i,weights=a.dt),end)
np.testing.assert_array_equal(np.bincount(i,weights=a.event),d.abort)
pd.DataFrame([dict(session_type=st,trials=len(d),positive_gaps=int(x.sum()),zero_gaps=int((~x).sum()),
                   max_gap_difference=(d.gap-d.LED_free_gap_s.fillna(0)).abs().max(),aborts_with_gap=int(d.abort[x].sum()),
                   q25=d.gap[x].quantile(.25),q50=d.gap[x].median(),q75=d.gap[x].quantile(.75),
                   total_intervals=len(a),risk_seconds=a.dt.sum(),events=a.event.sum())]).to_csv(out/"input_audit.csv",index=False)
# %% Direct Poisson fits, then independent checks against the published slopes and scores.
with TemporaryDirectory() as tmp:
    path=Path(tmp)
    a.to_csv(path/"intervals.csv",index=False)
    rscript=path/"audit_completed_gap_hazard.R"
    rscript.write_bytes((here/"audit_completed_gap_hazard.R").read_bytes())
    cmd=([os.environ["LED7_R_EXEC"],"--file="+str(rscript),"--args"] if os.environ.get("LED7_R_EXEC") else ["Rscript",str(rscript)])
    if not args.entry_curve_only and not args.saved_fits:
        subprocess.run(cmd+[str(path/"intervals.csv"),str(out),"history_audit"],check=True)
    if args.history_audit_only:
        raise SystemExit(0)
    if args.saved_fits:
        assert (path/"intervals.csv").read_bytes() == (args.saved_fits/"intervals.csv").read_bytes()
        path=args.saved_fits
    else:
        subprocess.run(cmd+[str(path/"intervals.csv"),tmp]+(["entry_curve_only"] if args.entry_curve_only else []),check=True)
    coef=pd.concat(pd.read_csv(path/f"coef_{k}.csv") for k in range(6))
    pred=pd.concat(pd.read_csv(path/f"pred_{k}.csv").assign(fold=k) for k in range(1,6))
    a=a[["id","fold","start","stop","event","dt"]].merge(pred,on=["id","fold"],validate="one_to_one")
coef.to_csv(out/(prefix+"coefs.csv"),index=False)
b=coef.query("fold==0")
orig=pd.read_csv(ref/"coefficients_0.600.csv").query("term=='gap_s' and period=='early'").set_index("model")
if not args.entry_curve_only:
    for m,old in [("one_intercept","one_fix_interactions"),("linear","two_fix_interactions")]:
        row=b[b.model==m].iloc[0]
        np.testing.assert_allclose([row.beta,row.se],orig.loc[old,["beta","se"]].astype(float),atol=3e-7,rtol=0)
    np.testing.assert_allclose(b[b.model=="ten_seconds"].beta/10,b[b.model=="linear"].beta.values,atol=1e-7,rtol=0)
folds=[]
for k,g in a.groupby("fold"):
    for m in models:
        rates=g[m].to_numpy()
        _,ranks=np.unique(np.log(rates).round(10),return_inverse=True)
        s=incident_auc(g.start.to_numpy(),g.stop.to_numpy(),ranks+1,g.event.to_numpy())
        folds.append(dict(fold=k,model=m,scored=np.isfinite(s).sum(),auc=np.nanmean(s),
                          log_likelihood=(g.event*np.log(rates)-g.dt*rates).sum()))
folds=pd.DataFrame(folds)
folds.to_csv(out/(prefix+"folds.csv"),index=False)
scores=[]
for m,g in folds.groupby("model"):
    scores.append(dict(model=m,auroc=np.average(g.auc,weights=g.scored),log_likelihood=g.log_likelihood.sum(),
                       scored=g.scored.sum()))
scores=pd.DataFrame(scores).set_index("model")
scores.to_csv(out/(prefix+"scores.csv"))
oldauc=pd.read_csv(ref/"comparison.csv").set_index("model").at["two_fix_interactions","auroc"]
if not args.entry_curve_only:
    np.testing.assert_allclose(scores.at["linear","auroc"],oldauc,atol=2e-6,rtol=0)
print(st,scores,flush=True)
