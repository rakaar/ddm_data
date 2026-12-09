# %%
"""Score matched pammtools/lme4 fits using the original five folds and incident AUROC."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from incident_auc import incident_auc

here = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("fit_directory", type=Path, help="Output directory from compare_s8_two_bin_pamm.R")
fits = parser.parse_args().fit_directory
original = here / "results/s8_two_bin_intended_fix"
out = here / "results/s8_two_bin_pamm_comparison"
out.mkdir(exist_ok=True)
d = pd.read_csv(original / "heldout_rates.csv.gz")
pred = pd.concat(pd.read_csv(fits / f"fold_{k}.csv").assign(fold=k) for k in range(1, 6))
models = ["separate_history", "shared_fix", "separate_fix"]
d = d.merge(pred, on=["fold", "id"], how="left", validate="one_to_one", suffixes=("_lme4", "_pamm"))
assert len(pred) == len(d)

# %% Full-data coefficients and out-of-fold risks.
betas = []
folds = []
summary = []
for m in models:
    coef_file = (original / f"{m}_coefficients.csv" if m != "separate_history"
                 else original.parent / "s8_two_bin_rates/coefficients.csv")
    old = pd.read_csv(coef_file).query("period in ['early', 'late']")[["term", "period", "beta"]]
    new = pd.read_csv(fits / f"{m}_betas.csv")
    paired = old.merge(new, on=["term", "period"], how="outer", validate="one_to_one",
                       suffixes=("_lme4", "_pamm"))
    assert not paired.isna().any().any()
    paired["delta"] = paired.beta_pamm - paired.beta_lme4
    betas.append(paired.assign(model=m))

    per_event = {}
    for package in ["lme4", "pamm"]:
        name = f"{m}_{package}"
        assert np.isfinite(d[name]).all() and (d[name] > 0).all()
        auc = np.full(len(d), np.nan)
        for k, g in d.groupby("fold"):
            _, ranks = np.unique(np.log(g[name]).round(10), return_inverse=True)
            auc[g.index] = incident_auc(g.start.to_numpy(), g.stop.to_numpy(),
                                        ranks + 1, g.event.to_numpy())
            folds.append(dict(model=m, package=package, fold=k, auc=np.nanmean(auc[g.index])))
        assert np.array_equal(np.isfinite(auc), d.event == 1)
        per_event[package] = np.nanmean(auc)
    baseline = pd.read_csv(original / "validation.csv").query("model == @m and period == 'all'")
    np.testing.assert_allclose(per_event["lme4"], baseline.time_matched_auc.item(), atol=1e-12, rtol=0)
    rel = abs(d[f"{m}_pamm"] / d[f"{m}_lme4"] - 1)
    summary.append(dict(model=m, auc_lme4=per_event["lme4"], auc_pamm=per_event["pamm"],
                        delta_auc=per_event["pamm"] - per_event["lme4"],
                        max_abs_beta_difference=paired.delta.abs().max(),
                        median_relative_rate_difference=rel.median(),
                        max_relative_rate_difference=rel.max(), intervals=len(d),
                        trials=len(d[["animal","session","trial"]].drop_duplicates()), aborts=d.event.sum()))
pd.concat(betas).to_csv(out / "coefficients.csv", index=False)
pd.DataFrame(folds).to_csv(out / "fold_auroc.csv", index=False)
pd.DataFrame(summary).to_csv(out / "comparison.csv", index=False)
print(pd.DataFrame(summary).to_string(index=False))
