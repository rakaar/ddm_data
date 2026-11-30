# LED7 trial history and abort prediction

[Public interactive results](https://led7-abort-history-experiments.rakaar.chatgpt.site) for rats 92, 93, 98, 99, 100 and 103 in session types 7–9. Each dot is the highest of six rat-specific weighted AUROCs, pooled over five whole-session test folds. The hover card gives the formula and all six scores. Experiment 0 is the constant-score chance reference.

## Reproducing the eleven models

Run these commands from the ddm_data root with the standardized LED7 session CSVs in `raw_data/`. The saved `results/three_lag_abort_accuracy/heldout_predictions.csv.gz` fixes the original trial IDs, fold assignments, outcomes and scoring weights. `features.py` locates inputs and results. `three_lag_design.py` constructs history from the original within-session trial sequence.

```bash
.venv/bin/python fitting_aborts/led7_abort_history_search/fit_history_only_glms.py
.venv/bin/python fitting_aborts/led7_abort_history_search/fit_history_trial_fraction.py
.venv/bin/python fitting_aborts/led7_abort_history_search/fit_history_trial_fraction.py --add-time-to-cnp raw
.venv/bin/python fitting_aborts/led7_abort_history_search/fit_history_trial_fraction.py --add-time-to-cnp log1p
```

The first command fits models 1–7 using past light, reward, hold time, abort, movement time and older abort fraction in successive subsets. The second fits models 8 and 9 with retrospective trial fraction and then a Gaussian session random intercept. The last two commands fit model 10 with raw entry time and model 11 with log(1 + entry time). Each uses one entry-time coefficient. The last three commands use `session_intercept_likelihood.py` to fit the mixed models and integrate over the session intercept distribution for new sessions.

The four output directories under `results/` are `history_only_glms_six_rats`, `history_trial_fraction_six_rats`, `history_trial_fraction_entry_time_six_rats` and `history_trial_fraction_log_entry_time_six_rats`, in run order. Each contains held-out probabilities, fold estimates and a cumulative score table. The final `five_fold_auroc.csv` contains 198 rat/type/model scores over 245,351 eligible trials.

`led7_abort_history_site.zip` contains the published static site from Sites source commit `e32a9d55990a8e2fab277a3e2235499eedd3b4ef`. Extract and open `dist/index.html` to explore offline.
