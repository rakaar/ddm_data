# %% Append the reviewed human NPL+alpha figures to the dated result book.
from pathlib import Path
import json
import shutil
import zipfile
import hashlib
import pandas as pd

human=Path(__file__).resolve().parent
repo=human.parent
original=human/'visual_npl_alpha_shared_gaussian_delay_rt_choice_lapse_0_1p8s'
fit=original.with_name(original.name+'_wide_lambda_t0')
date='2026-11-23'
assets=repo/'docs/assets/results'/date/'human_visual_npl_alpha'
assets.mkdir(parents=True,exist_ok=True)
page=repo/'docs/results'/f'{date}.md'
section='Human RT: visual NPL + alpha with shared Gaussian delay'
prefix=f'../assets/results/{date}/human_visual_npl_alpha/'
alpha=pd.read_csv(fit/'alpha_diagnostics.csv').set_index('Group')
quality=pd.read_csv(fit/'fit_quality.csv')
params=pd.read_csv(fit/'parameter_summary.csv')
simulation=original/'synthetic_recovery'
rec=json.loads((simulation/'confirmed/recovery_validation.json').read_text())
short=json.loads((simulation/'recovery_validation.json').read_text())
for receipt in ['mapping_validation.json','posterior_validation.json','figure_validation.json','visual_inspection.json']:
    assert (fit/receipt).is_file(),receipt

figures=[f'visual_npl_alpha_{kind}.{ext}' for kind in ['data_model','parameters'] for ext in ['png','pdf']]
tables=['parameter_summary.csv','alpha_diagnostics.csv','fit_quality.csv','condition_metrics.csv',
        'derived_parameters.csv','FIT_SPECIFICATION.md','original_vs_widened_posteriors.csv',
        'original_vs_widened_fit_quality.csv','prior_comparison_validation.json']
for name in figures+tables:shutil.copy2(fit/name,assets/name)
sources=[human/(n+'.py') for n in ['fit_human_visual_npl_alpha','human_visual_npl_alpha','validate_human_visual_npl_alpha_simulation',
    'verify_human_visual_npl_alpha','report_human_visual_npl_alpha','publish_human_visual_npl_alpha','gaussian_delay_likelihood_wide',
    'human_gaussian_delay_svi_utils_wide','human_shared_gaussian_delay_svi_utils','human_gamma_omega_variants_svi_utils',
    'human_gamma_omega_delay500_svi_utils','human_plain_ddm_diagnostics_utils','human_reactive_tied_svi_utils']]
sources.extend([human/'compare_human_visual_npl_alpha_priors.py',human/'plot_human_visual_npl_alpha_gamma_omega.py',
                repo/'fit_animal_by_animal/numpyro_vanilla_condition_delay_svi_utils.py',
                repo/'fit_animal_by_animal/numpyro_npl_alpha_svi_utils.py',
                repo/'fit_each_condn/svi_gamma_omega_likelihood_utils.py'])
for p in [sources[0],sources[1]]:shutil.copy2(p,assets/p.name)
shutil.copy2(simulation/'noiseless_alpha_sensitivity.csv',assets/'noiseless_alpha_sensitivity.csv')
sample_names=['posterior_samples.npz','derived_posterior_draws.npz','posterior_summary.csv','covariance.csv','correlation.csv']
with zipfile.ZipFile(assets/'visual_npl_alpha_posteriors.zip','w',zipfile.ZIP_DEFLATED) as z:
    for group in ['control','asd']:
        for name in sample_names:z.write(fit/group/name,f'{group}/{name}')
        z.write(fit/group/'conditions.csv',f'{group}/conditions.csv')
with zipfile.ZipFile(assets/'visual_npl_alpha_audits.zip','w',zipfile.ZIP_DEFLATED) as z:
    baseline=human/'pooled_asl_shared_omega_shared_gaussian_delay_rt_choice_lapse_svi_0_1p8s_mu1000ms_sigma0p5ms'
    source_inputs=[human/'simultaneous_rt_extraction.json',human/'requirements_human_shared_delay_cpu.txt',
                   baseline/'control/initialization.json',baseline/'asd/initialization.json']
    for p in sources+source_inputs:z.write(p,Path('source')/p.relative_to(repo))
    for p in fit.iterdir():
        if p.is_file() and p.suffix in ('.csv','.md','.json'):z.write(p,p.name)
    for group in ['control','asd']:
        for name in ['run_config.json','convergence.csv','convergence_summary.json','preflight.json','conditions.csv',
                     'posterior_summary.csv','covariance.csv','correlation.csv']:
            z.write(fit/group/name,f'{group}/{name}')
    for p in simulation.rglob('*'):
        if p.is_file() and p.suffix in ('.csv','.json') and p.name not in ['selected_trials.csv','simulated_trials.csv']:
            z.write(p,Path('original_priors_synthetic_recovery')/p.relative_to(simulation))
    for group in ['control','asd']:
        z.write(original/group/'run_config.json',f'original_priors/{group}/run_config.json')
    for p in (fit/'gamma_omega_comparison').glob('*.csv'):
        z.write(p,Path('gamma_omega_comparison')/p.name)
for p in assets.iterdir():
    if p.suffix=='.zip':
        with zipfile.ZipFile(p) as z:assert z.testzip() is None
(assets/'hashes.json').write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest()
    for p in sorted(assets.iterdir()) if p.name!='hashes.json'},indent=2))
lines=[f'## {section}','',
       'The three figures on this page use the widened-prior NPL + alpha refits. Only the priors on the sensory exponent λ and the time constant T₀ changed. The directly fitted Gamma–Omega estimates are the original reference.', '',
       'The fits use the same 6,574 Control trials (11 participants) and 4,770 ASD trials (8 participants) as the final Gamma–Omega model. All trials are valid simultaneous RT trials in the inclusive 0–1.8 s window. Both choices and all four RTs below 200 ms contribute. Participants and sessions contribute their observed trials.',
       '',
       'One set of ten parameters per group governs all 20 pairs of visual stimuli. For each square, the input is luminance minus 7.72 cd/m², relative to 1 cd/m². The table establishes this calibration offset but leaves its physical origin unspecified. Each channel’s normalized response depends on its own intensity and the opposite square, whose contribution has fitted weight α. The two responses determine signed Gamma and Omega for that stimulus pair.',
       '',
       'The reactive accumulator uses one group-specific Gaussian delay, truncated below zero. Each stimulus pair has its own normalization for reaching either bound within 1.8 s after integrating delay. Retained-trial lapses have uniform RT on 0–1.8 s and a fitted right-choice probability.',
       '',f'![Five pooled RTDs, psychometric and chronometric for Control and ASD]({prefix}{figures[0]})','',
       'The steps show 20 ms RT histograms. Dots show pooled empirical choice proportions and mean RTs. Bars give the across-participant sample SEM about those dots. Model curves use arithmetic posterior means and observed retained-trial frequencies. Both ASLs are combined for display, and the RTDs and chronometrics also combine opposite signs.',
       '',f'[Full-size data and model figure]({prefix}{figures[0]}) · [PDF]({prefix}{figures[1]})',
       '',f'![Ten equally sized parameter panels, including alpha estimates]({prefix}{figures[2]})','',
       'Points and bars show parameter means and 95% equal-tailed pooled-trial variational intervals. The dashed line at α = 1 marks the ordinary, equal-weight NPL normalization rule.',
       '',f'[Full-size parameter comparison]({prefix}{figures[2]}) · [PDF]({prefix}{figures[3]})',
       '','### How well is alpha identified?','',
       'Alpha has a trapezoidal prior spanning 0–4, flat from 0.1 to 3.8. The final column gives the strongest signed correlation of α with another sensory parameter in the fitted joint variational distribution.',
       '','| Group | α mean | 95% interval | 0.5th–99.5th percentiles | Posterior SD / prior SD | Strongest sensory correlation |',
       '|---|---:|---:|---:|---:|---|']
for group,r in alpha.iterrows():
    cor=r.filter(like='correlation_')
    k=cor.abs().idxmax()
    lines.append(f'| {group} | {r["mean"]:.3f} | {r.q025:.3f}–{r.q975:.3f} | {r.q005:.3f}–{r.q995:.3f} | {r.sd_ratio:.3f} | {k.removeprefix("correlation_")} ({cor[k]:+.3f}) |')
inside='includes' if rec['alpha_truth_in_interval'] else 'misses'
lines.extend(['',f'The original-prior recovery experiment used an independent Wiener simulation with α = 2.6. The 20,000-update recovery pilot estimated {short["alpha_mean"]:.3f} and stopped while loss was improving. Under the full stopping rule the estimate was {rec["alpha_mean"]:.3f} (95% interval {rec["alpha95"][0]:.3f}–{rec["alpha95"][1]:.3f}), which {inside} the generating value. Across 20 simulated conditions the largest absolute choice-probability error was {rec["max_p_right_error"]:.3f}; the mean maximum RT CDF discrepancy was {rec["mean_cdf_gap"]:.3f}.',
    '',('The recovery fit reproduced the predictions while missing the known alpha. This limits mechanistic interpretation of the human alpha estimates.' if not rec['alpha_truth_in_interval'] else 'Recovery in this one simulation provides a design-specific check. Tradeoffs with the other sensory parameters limit precision.'),
    'The group intervals describe uncertainty under a pooled-trial variational approximation. Participant-level variability would require a separate analysis.'])
profile=pd.read_csv(simulation/'noiseless_alpha_sensitivity.csv').set_index('fixed_alpha').loc[[2.,3.5]]
lines.extend(['',f'In a separate noise-free check, the target α was 2.6. Fixing α at either 2.0 or 3.5 and adjusting the other four sensory parameters reproduced Gamma within {profile.max_abs_gamma_error.max():.3f} and Omega within {100*profile.max_relative_omega_error.max():.1f}% across all 20 pairs. This illustrates a parameter tradeoff for this stimulus design. [Noise-free sensitivity table]({prefix}noiseless_alpha_sensitivity.csv)'])
near=params[(params.lower_distance_fraction<.02)|(params.upper_distance_fraction<.02)]
near_labels=[]
for r in near.itertuples():
    side='lower' if r.lower_distance_fraction<r.upper_distance_fraction else 'upper'
    q=r.q005 if side=='lower' else r.q995
    near_labels.append(f'{r.Group} {r.parameter} ({side}, {q:.4g})')
lines.extend(['','The 0.5th/99.5th percentile audit uses a descriptive proximity threshold of 2% of hard-range width. '+
    ('Entries within that distance are '+', '.join(near_labels)+'.' if near_labels else 'All parameters cleared that margin.'),
    '','### Matched-trial fit quality','',
    'Log likelihoods are evaluated at physical posterior means on the same observed trials. Larger values indicate better in-sample likelihood. Choice RMSE averages the ten signed differences, the CDF column averages the maximum empirical/model CDF gap over those differences, and mean RT RMSE averages the five absolute differences.',
    '','| Group | ASL (cd/m²) | Model | Trials | Joint log likelihood | RT log likelihood | Choice RMSE | Mean CDF gap | Mean RT RMSE (ms) |',
    '|---|---|---|---:|---:|---:|---:|---:|---:|'])
for r in quality.itertuples():
    lines.append(f'| {r.Group} | {r.ASL} | {r.model} | {r.n:,} | {r.joint_log_likelihood:.1f} | {r.marginal_rt_log_likelihood:.1f} | {r.psychometric_rmse:.4f} | {r.mean_signed_cdf_gap:.4f} | {r.chronometric_rmse_ms:.2f} |')
observed=pd.read_csv(fit/'psychometric.csv')
for group in ['Control','ASD']:
    compared=quality[(quality.Group==group)&(quality.ASL=='pooled')].set_index('model')
    metrics=['joint_log_likelihood','marginal_rt_log_likelihood']
    diff=compared.loc['NPL+alpha',metrics]-compared.loc['Gamma-Omega',metrics]
    points=observed.loc[observed.Group.eq(group)]
    worst=points.loc[(points.model-points.data).abs().idxmax()]
    lines.extend(['',f'{group} had a joint log-likelihood difference of {diff.joint_log_likelihood:+.1f} and a marginal RT log-likelihood difference of {diff.marginal_rt_log_likelihood:+.1f} (NPL + alpha minus Gamma–Omega). The largest pooled psychometric discrepancy occurred at {worst.signed_delta:+g} dB, with observed P(right) {worst.data:.3f} and predicted {worst.model:.3f}.'])
lines.extend(['','### Original versus widened priors','',
    'For λ the hard interval expanded from 0.5–5 to 0.5–15 and the flat interval from 1–3 to 1–12. For T₀ the hard interval expanded from 20–800 ms to 0.5–800 ms and the flat interval from 40–400 ms to 3–400 ms.',
    '', '| Group | Parameter | Original mean [0.5th, 99.5th] | Refit mean [0.5th, 99.5th] | Draws outside flat region, original → refit |',
    '|---|---|---:|---:|---:|'])
tails=pd.read_csv(fit/'original_vs_widened_posteriors.csv').set_index(['Group','parameter','fit'])
change=pd.read_csv(fit/'original_vs_widened_fit_quality.csv').query("ASL == 'pooled'")
for group in ['Control','ASD']:
    for name,unit,k in [('rate_lambda','λ',1),('T_0','T₀ (ms)',1000)]:
        intervals=[];fractions=[]
        for version in ['original','widened']:
            r=tails.loc[group,name,version]
            intervals.append(f'{k*r["mean"]:.2f} [{k*r.q005:.2f}, {k*r.q995:.2f}]')
            fractions.append(f'{100*(r.fraction_below_flat+r.fraction_above_flat):.2f}%')
        lines.append(f'| {group} | {unit} | {intervals[0]} | {intervals[1]} | {" → ".join(fractions)} |')
for group in ['Control','ASD']:
    lam=tails.loc[group,'rate_lambda','widened']
    t0=tails.loc[group,'T_0','widened']
    lines.extend(['', f'In {group}, {100*lam.fraction_above_original_hard:.2f}% of refit λ draws exceed the former hard ceiling of 5. '
        f'{100*t0.fraction_below_original_hard:.2f}% of refit T₀ draws fall below the former hard floor of 20 ms.'])
lines.extend(['', 'These changes compare the same NPL + alpha model on identical retained trials. Positive log-likelihood changes favor the refit. Negative error changes indicate a closer fit.',
    '', '| Group | Δ joint log likelihood | Δ RT log likelihood | Δ choice RMSE | Δ mean CDF gap | Δ mean RT RMSE (ms) |',
    '|---|---:|---:|---:|---:|---:|'])
for r in change.itertuples():
    lines.append(f'| {r.Group} | {r.joint_log_likelihood_change:+.2f} | {r.marginal_rt_log_likelihood_change:+.2f} | {r.psychometric_rmse_change:+.5f} | {r.mean_signed_cdf_gap_change:+.5f} | {r.chronometric_rmse_ms_change:+.2f} |')
refit_tails=tails.xs('widened',level='fit').loc[(slice(None),['rate_lambda','T_0']),:]
if (refit_tails[['fraction_below_flat','fraction_above_flat']]==0).all().all():
    lines.extend(['','All 10,000 draws per group for λ and T₀ fall inside their respective flat regions. Both widened priors give the fitted posteriors room on each side.'])
for r in change.itertuples():
    if r.max_signed_cdf_gap_change>0:
        lines.extend(['',f'{r.Group}’s largest signed-condition CDF gap increased from {r.max_signed_cdf_gap_original:.3f} to {r.max_signed_cdf_gap_widened:.3f}. Its mean gap across signed conditions changed from {r.mean_signed_cdf_gap_original:.3f} to {r.mean_signed_cdf_gap_widened:.3f}.'])
lines.extend(['', f'[Original and refit scores by group and ASL]({prefix}original_vs_widened_fit_quality.csv) · [Both tails and taper occupancy for all parameters]({prefix}original_vs_widened_posteriors.csv) · [Matched-trial and posterior hashes]({prefix}prior_comparison_validation.json)',
    '','### Fit records',''])
for group in ['Control','ASD']:
    s=json.loads((fit/group.lower()/'convergence_summary.json').read_text())
    status='confirmed' if s['confirmed'] else 'unconfirmed at the update cap'
    lines.append(f'- {group} restored update {s["restored_best_step"]:,} after running {s["completed_steps"]:,} updates. The loss minimum was {status} ({s["confirmation_windows"]} subsequent 1,000-update windows).')
lines.extend(['',f'[Fitter source]({prefix}{sources[0].name}) · [Stimulus and likelihood source]({prefix}{sources[1].name}) · [Fit specification]({prefix}FIT_SPECIFICATION.md)',
    '',f'[Parameters and bounds]({prefix}parameter_summary.csv) · [Alpha diagnostics]({prefix}alpha_diagnostics.csv) · [Derived Gamma and Omega]({prefix}derived_parameters.csv) · [Fit quality]({prefix}fit_quality.csv) · [Condition discrepancies]({prefix}condition_metrics.csv)',
    '',f'[10,000 aligned posterior draws per group]({prefix}visual_npl_alpha_posteriors.zip) · [Source, stopping, simulation, and verification bundle]({prefix}visual_npl_alpha_audits.zip) · [Artifact hashes]({prefix}hashes.json)'])
start='<!-- human-visual-npl-alpha:start -->';end='<!-- human-visual-npl-alpha:end -->'
block=start+'\n'+'\n'.join(lines)+'\n'+end
old=page.read_text() if page.exists() else f'# Results for {date}\n'
if start in old:old=old[:old.index(start)]+block+old[old.index(end)+len(end):]
else:old=old.rstrip()+'\n\n'+block+'\n'
# The directly fitted reference stays fixed. Update the mechanistic curves and
# both rows of the existing measured-difference comparison in the same page edit.
third=assets.parent/'human_gamma_omega_comparison'
stem='human_visual_npl_alpha_vs_direct_gamma_omega'
for ext in ['.png','.pdf','.csv']:
    shutil.copy2(fit/'gamma_omega_comparison'/(stem+ext),third/(stem+ext))
shutil.copy2(human/'plot_human_visual_npl_alpha_gamma_omega.py',third/'plot_human_visual_npl_alpha_gamma_omega.py')
points=pd.read_csv(fit/'gamma_omega_comparison'/(stem+'.csv'))
levels=pd.read_csv(fit/'gamma_omega_comparison/omega_level_changes.csv').set_index('Group')
head,section_text=old.split('## Human RT: predicted versus directly fitted Gamma and Omega',1)
section_lines=section_text.splitlines()
for group,r in levels.iterrows():
    p=points[(points.Group==group)&points.ASL_cd.eq(20)]
    gap=p.loc[p.gamma_npl_minus_direct.abs().idxmax()]
    match=[i for i,line in enumerate(section_lines) if line.startswith(f'| {group} |')]
    assert len(match)==1
    section_lines[match[0]]=(f'| {group} | {gap.signed_delta:+g} dB, {gap.gamma_npl:.2f} predicted, {gap.gamma_direct:.2f} directly fitted '
        f'| {gap.omega_direct:.2f} | {r.omega_percent_change:+.1f}% (95% interval {r.q025:+.1f}% to {r.q975:+.1f}%) |')
old=head+'## Human RT: predicted versus directly fitted Gamma and Omega'+'\n'.join(section_lines)+'\n'
page.write_text(old)
idx=repo/'docs/results/index.md'
entry=f'- [{date} · Human visual NPL + alpha]({date}.md#human-rt-visual-npl-alpha-with-shared-gaussian-delay)'
if entry not in idx.read_text():idx.write_text(idx.read_text().rstrip()+'\n'+entry+'\n')
nav=repo/'mkdocs.yml'
entry=f'      - "{date}": results/{date}.md'
if entry not in nav.read_text():
    current=nav.read_text()
    before='      - "2026-11-12": results/2026-11-12.md'
    assert before in current
    nav.write_text(current.replace(before,before+'\n'+entry,1))
print(page)
