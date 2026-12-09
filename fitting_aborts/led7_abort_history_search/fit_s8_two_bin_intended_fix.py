# %%
"""Paired comparison on the original type-8 risk sets, folds and history purge."""
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import pandas as pd
import numpy as np

here = Path(__file__).resolve().parent
old = here / "results/s8_two_bin_rates"
out = here / "results/s8_two_bin_intended_fix"
out.mkdir(exist_ok=True)
keys = ["animal","session","trial"]
d = pd.read_csv(old/"heldout_rates.csv.gz")
fix = pd.read_csv(here.parents[1]/"raw_data/LED7_s8.csv",usecols=keys+["intended_fix"])
d = d.merge(fix,on=keys,how="left",validate="many_to_one")
assert d.id.is_unique and d.intended_fix.notna().all()
stop = d.groupby(keys).agg(stop=("stop","max"),abort=("event","sum"),fix=("intended_fix","first"))
np.testing.assert_allclose(stop.loc[stop.abort==0,"stop"],stop.loc[stop.abort==0,"fix"])
assert (stop.loc[stop.abort==1,"stop"]<stop.loc[stop.abort==1,"fix"]).all()
with TemporaryDirectory() as tmp:
    work = Path(tmp)
    d.to_csv(work/"intervals.csv",index=False)
    script = str(here/"s8_two_bin_intended_fix.R")
    cmd = [os.environ["LED7_R_EXEC"],"--file="+script,"--args"] if os.environ.get("LED7_R_EXEC") else ["Rscript",script]
    subprocess.run(cmd+[tmp,str(out)],check=True)
    for model in ["shared_fix","separate_fix"]:
        preds = pd.concat(pd.read_csv(work/f"{model}_{k}.csv") for k in range(1,6))
        assert len(preds)==len(d) and np.isfinite(preds.rate).all() and (preds.rate>0).all()
        d=d.merge(preds.rename(columns={"rate":model}),on="id",how="left",validate="one_to_one")
        assert d[model].notna().all()
d.to_csv(out/"heldout_rates.csv.gz",index=False)
