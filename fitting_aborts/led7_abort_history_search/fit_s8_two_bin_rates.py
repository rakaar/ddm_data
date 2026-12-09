# %%
"""Fit and validate two-bin type-8 abort hazard models on the saved trial folds."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess

import numpy as np
import pandas as pd

# %% Assemble the complete waiting time of each eligible trial.
here = Path(__file__).resolve().parent
repo = here.parents[1]
out = here / "results/s8_two_bin_rates"
out.mkdir(exist_ok=True)
cut = .6
key = ["animal", "session", "trial"]
d = pd.read_csv(here / "results/pooled_trial_led_gap_glmm/heldout_trials.csv.gz").query("session_type==8")
d = d.merge(pd.read_csv(repo / "raw_data/LED7_s8.csv",usecols=key+["timed_fix","LED_trial","abort_event"]),
            how="left",on=key,validate="one_to_one")
d = d.merge(pd.read_csv(repo / "juan_LED7_csvs_sess_type/outLED7_sess_type_8.csv",usecols=key+["LED_onset"]),
            how="left",on=key,validate="one_to_one")
assert d.led.eq(d.LED_trial).all() and d.abort.eq(d.abort_event.eq(3)).all()
end = np.where(d.abort==1,d.timed_fix,d.intended_fix)
onset = np.where(d.led==1,d.LED_onset,np.inf)
assert np.all(np.isfinite(end) & (end>0) & (end<=d.intended_fix)) and not np.isnan(onset).any()
assert not np.any((d.abort==1)&((end==cut)|(end==onset)))
d = d.rename(columns={"previous_reward":"previous_correct","previous_LED_experienced":"previous_light"})
features = key + ["fold","previous_scored_fold","previous_correct","previous_abort","previous_light"]
parts = []
for late, (lo,hi) in enumerate([(0,cut),(cut,np.inf)]):
    for light in (0,1):
        start = np.maximum(lo,onset) if light else np.full(len(d),lo)
        stop = np.minimum(end,hi) if light else np.minimum(np.minimum(end,hi),onset)
        keep = stop > start
        r = d.loc[keep,features].copy()
        r["start"],r["stop"] = start[keep],stop[keep]
        r["seconds"] = r.stop-r.start
        r["late"],r["light"] = late,light
        r["event"] = (d.abort[keep].eq(1) & (stop[keep]==end[keep])).astype(int)
        parts.append(r)
intervals = pd.concat(parts,ignore_index=True)
intervals.index.name = "id"
checks = intervals.groupby(key)[["event","seconds"]].sum().reindex(pd.MultiIndex.from_frame(d[key]))
np.testing.assert_array_equal(checks.event,d.abort)
np.testing.assert_allclose(checks.seconds,end)
intervals.groupby(["late","light"]).agg(events=("event","sum"),seconds=("seconds","sum")).to_csv(out/"counts.csv")

# %% Fit on all eligible time, keeping trial folds intact and honoring the original history purge.
with TemporaryDirectory() as tmp:
    work = Path(tmp)
    intervals.to_csv(work / "intervals.csv")
    if os.environ.get("LED7_R_EXEC"):
        cmd = [os.environ["LED7_R_EXEC"],"--file="+str(here/"s8_two_bin_rates.R"),"--args"]
    else:
        cmd = ["Rscript",str(here/"s8_two_bin_rates.R")]
    subprocess.run(cmd+[tmp,str(out)],check=True)
    preds = pd.concat(pd.read_csv(p) for p in work.glob("pred_*.csv")).set_index("id")
    assert len(preds)==len(intervals) and preds.index.is_unique and np.isfinite(preds).all().all()
    scored = intervals.join(preds,validate="one_to_one")
    assert scored[preds.columns].notna().all().all()
scored.to_csv(out/"heldout_rates.csv.gz")
