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

## Pooled rat and session GLMMs on trial-level folds

Run `.venv/bin/python fitting_aborts/led7_abort_history_search/fit_pooled_trial_led_gap_glmm.py` with R and `lme4` installed. The script calls `Rscript` (override its path with `RSCRIPT`). It uses the original six-rat trial IDs, Juan’s fixation-referenced `LED_onset`, and five new within-session folds seeded with 20261204. Within each fold it excludes training trials whose immediate predecessor is held out.

Each session type has four logistic GLMMs. All four include previous reward, in-port light exposure and abort, with Gaussian random intercepts for rat and recording session within rat. We fit each combination of including or omitting current intended fixation and the completed LED-free gap. The gap term contributes only after previous light exposure and uses the current exit time on some trials.

Method (a) randomly subsamples training valid trials to the number of aborts. Method (b) uses all training rows and assigns half the total weight to each outcome. Test weights equalize the four outcome × current LED cells within each rat and fold. Pool held-out predictions across rats and folds to obtain one AUROC per type and model. The `results/pooled_trial_led_gap_glmm/` directory contains the score table, scored trials and sampling indicators, training counts, raw-scale coefficients and training-session random intercepts.

The figure script `plot_led_free_gap_example.py` reproduces the three session-type timelines and their interval CSVs under `docs/assets/results/2026-12-04/`. The December 4 result-book page documents the gap, the four model formulas, and the balanced AUROC tables.

## Previous light and the two-bin abort hazard

The December 4 coefficient figures use the subsampled gap and current-exposure fits (`fit_subsampled_gap_coefficients.R`, `fit_subsampled_current_exposure.py`, `subsampled_current_exposure.R`). The current-assignment and type-8 intended-fixation comparisons and accompanying plot scripts use the same trial design.

For the December 9–10 figures, run `fit_s7_two_bin_cutoffs.py --interaction-fix-intercepts --session-type 7` (or 8 or 9). Add `--led-gap` for the scheduled/imputed gap or `--completed-gap` for the retrospective gap. The script runs `compare_s8_two_bin_pamm.R` with R packages pammtools and mgcv. The type-8 two-bin fit and comparison scripts record the earlier model comparisons. `incident_auc.py` ranks held-out aborts against simultaneous controls. The single-intercept, two-intercept, LED-onset and history plot scripts read saved estimates. `plot_interaction_fix_intercepts.py` draws the final six panels with the corresponding gap option.

`audit_completed_gap_hazard.py` reconstructs the gap and fits independent Poisson models through `audit_completed_gap_hazard.R`. Run once per session type, then run `plot_completed_gap_audit.py`. Tables and the diagnostic figure are in `results/completed_gap_audit/`. Only the gap ending at fixation entry avoids using the current exit in the gap calculation. The December 10 result-book page documents all three cases for coding the completed gap.
