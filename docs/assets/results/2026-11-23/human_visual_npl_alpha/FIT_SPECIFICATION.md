# Human visual NPL + alpha with widened λ and T₀ priors

## Selection and parameters

Fit Control and ASD separately to the joint RT and choice of valid simultaneous RT trials from 0 through 1.8 s. Control contributes 6,574 trials from 11 participants and ASD contributes 4,770 trials from 8. The 56 longer trials are excluded. All four RTs below 200 ms are retained. The trial is the unit of weighting. Pool people and sessions within group. Evaluate both brightness levels and all ten signed differences as 20 stimulus pairs.

For each square set x = (measured luminance − 7.72 cd/m²) / (1 cd/m²). This equals 10 raised to the power of the stored square dB divided by 10. The calibration offset has an unknown physical origin. Let F_i = x_i^λ and define r_i = F_i / (F_i^ℓ + α F_other^ℓ). For dimensionless bounds ±1, Gamma = θ_E (r_R − r_L)/(r_R + r_L) and Omega = (r_R + r_L)/(T₀ θ_E²) per second. Each group estimates its own scalar α. The equal-weight NPL value is 1.

Each trial starts at 2w − 1. An independent Gaussian delay with mean parameter μ and SD parameter σ is truncated below zero and added to decision time. Divide the convolved joint bound-specific density by the convolved either-bound response mass from 0 to 1.8 s for that stimulus pair. The retained-trial mixture adds uniform lapse density p q_y / 1.8 to the reactive component weighted by 1 − p, with q_right = q and q_left = 1 − q. This analysis uses only the reactive accumulator.

|Parameter|Hard limits|Flat region|Control start|ASD start|
|---|---|---|---:|---:|
|λ|0.5–15|1–12|1.8|1.8|
|ℓ|0–2|0.75–1.05|0.9|0.9|
|α|0–4|0.1–3.8|1|1|
|T₀ (s)|0.0005–0.8|0.003–0.4|0.15|0.15|
|θ_E|1–15|1.5–10|5|5|
|μ (s)|0–1|0.01–0.2|0.102787|0.173426|
|σ (s)|0.0005–0.3|0.01–0.15|0.05|0.05|
|w|0–1|0.4–0.6|0.447081|0.466031|
|p|0.0001–0.4|0.001–0.1|0.02|0.02|
|q|0.001–0.999|0.4–0.6|0.5|0.5|

All ten physical parameters have independent trapezoidal priors with linear tails. The exact nuisance starting values come from the saved original initialization of the final Gamma–Omega fit.

## Estimation and checks

Use float64 full-batch NumPyro SVI and a full-rank normal guide with initial scale 0.1, one ELBO particle, seed 0 and ClippedAdam at 0.0002 with gradient clipping at 1. Each strictly lower average loss over a nonoverlapping 1,000-update window resets patience. Run 50,000 to 1,000,000 updates and restore the best window after 25 subsequent windows without improvement. Save 10,000 aligned physical posterior draws per group. Intervals summarize the pooled-trial variational approximation.

Check the stimulus mapping against the auditory kernel after exact coordinate conversion, Wiener simulation against analytic theory, synthetic recovery with known alpha, and density/CDF agreement, normalized mass, finite gradients and K/grid refinement at initialization and posterior means. The archived simulation and recovery checks used the original priors. The short synthetic diagnostic has a 20,000-update cap. The separate confirmed-run diagnostic uses the human stopping settings on the same simulated trials.

Evaluate curves at arithmetic means of the ten parameters. Pool stimulus-specific model predictions using observed trial frequencies. Psychometric and chronometric dots use pooled trials. Their SEM bars use the sample SD across participant-specific probabilities or mean RTs divided by the square root of the participant count.

The refit command uses `fit_human_visual_npl_alpha.py --prior-profile wide --group Control` or `--group ASD`. Compare both prior profiles on identical trial rows at their respective arithmetic posterior means. For each parameter, report the 0.5th and 99.5th percentiles and the fraction of draws outside the flat prior region.

## Reproduce the three figures and audits

Run from the repository root after both fits complete.

```bash
fit_dir=ASD_Human_Data/visual_npl_alpha_shared_gaussian_delay_rt_choice_lapse_0_1p8s_wide_lambda_t0
.venv/bin/python ASD_Human_Data/report_human_visual_npl_alpha.py --fit-dir "$fit_dir"
.venv/bin/python ASD_Human_Data/plot_human_visual_npl_alpha_gamma_omega.py --npl-dir "$fit_dir"
.venv/bin/python ASD_Human_Data/compare_human_visual_npl_alpha_priors.py --refit "$fit_dir"
.venv/bin/python ASD_Human_Data/verify_human_visual_npl_alpha.py --stage human --fit-dir "$fit_dir"
```
