# %%
"""Matched type-8 GLMMs of previous outcome and current light exposure."""
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

# %% Use the original trial order, validation folds, training masks and test weights.
here = Path(__file__).resolve().parent
results = here / "results"
out = results / "s8_exposure_intended_fix_comparison"
out.mkdir(exist_ok=True)
keys = ["session_type", "animal", "session", "trial", "fold", "abort", "led"]
d = pd.read_csv(results / "pooled_trial_led_gap_glmm/heldout_trials.csv.gz").query("session_type == 8")
e = pd.read_csv(results / "subsampled_current_exposure_with_gap_outcome_factor/predictions.csv.gz",
                usecols=keys + ["current_LED_experienced"]).query("session_type == 8")
assert d[keys].equals(e[keys])
d = d.merge(e, on=keys, validate="one_to_one")
expected_weights = d.groupby(["animal", "fold", "abort", "led"]).test_weight.sum().unstack(["abort", "led"])
np.testing.assert_allclose(expected_weights, np.broadcast_to(expected_weights.iloc[:, [0]], expected_weights.shape))

# %% Fit both formulas with the same lme4 procedure as the earlier figure.
models = ["without_intended_fix", "with_intended_fix"]
coefficients = []
scores = {}
heldout = d[keys + ["test_weight"]].copy()
for model in models:
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        d.to_csv(work / "design.csv", index=False)
        subprocess.run([os.environ.get("RSCRIPT", "Rscript"), str(here / "subsampled_current_exposure.R"),
                        tmp, tmp, "no_gap", "factor", model], check=True)
        co = pd.read_csv(work / "coefficients.csv")
        assert set(co.fit) == {"full", *(f"fold_{k}" for k in range(1, 6))}
        coefficients.append(co.assign(model=model))
        pred = pd.concat(pd.read_csv(p) for p in work.glob("pred_*.csv"))
    join = ["session_type", "animal", "session", "trial", "fold"]
    assert len(pred) == len(heldout)
    heldout = heldout.merge(pred.rename(columns={"pred": model}), on=join, how="left", validate="one_to_one")
    assert heldout[model].between(0, 1).all()
    scores[model] = roc_auc_score(heldout.abort, heldout[model], sample_weight=heldout.test_weight)
    print(model, scores[model], flush=True)

coefficients = pd.concat(coefficients, ignore_index=True)
coefficients.to_csv(out / "coefficients.csv", index=False)
pd.Series(scores, name="test_auroc").rename_axis("model").to_csv(out / "test_auroc.csv")
heldout.to_csv(out / "predictions.csv.gz", index=False)
