# %% Compare the saved visual NPL + alpha and 16-parameter human RT fits.
import os
os.environ.setdefault('JAX_PLATFORM_NAME', 'cpu')
import argparse
from pathlib import Path

import jax
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd

import human_visual_npl_alpha as visual

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--npl-dir', type=Path, default=visual.OUTPUT)
parser.add_argument('--direct-dir', type=Path, default=visual.BASELINE)
parser.add_argument('--output-dir', type=Path)
args = parser.parse_args()
output = args.output_dir or args.npl_dir/'gamma_omega_comparison'
output.mkdir(parents=True, exist_ok=True)
print(f'NPL + alpha: {args.npl_dir}\nDirect Gamma–Omega: {args.direct_dir}')
groups = ['Control', 'ASD']
levels = [20, 40]
group_colors = {'Control': '#4D4D4D', 'ASD': '#C24A7A'}
asl_colors = {20: '#1768A2', 40: '#CB661A'}
direct_color = '#222222'
stem = 'human_visual_npl_alpha_vs_direct_gamma_omega'
grid = np.linspace(-2, 2, 161)
saved = pd.read_csv(args.npl_dir/'derived_parameters.csv', float_precision='round_trip')

# %% Both models ran on the same trials. Match conditions by signed dB and ASL.
# A common ASL scales both offset-corrected luminances by the same factor.
def evidence(params, left, right):
    values = visual.expand(params, {'x_left': left, 'x_right': right})
    return values['gamma'], values['omega']

joint_curves = jax.jit(jax.vmap(evidence, in_axes=(0, None, None)))
measurements, trajectories, level_changes = [], [], []
for group in groups:
    npl = args.npl_dir/group.lower()
    direct = args.direct_dir/group.lower()
    keys = ['source_row', 'ASL_cd', 'signed_delta', 'Choice', 'RT_s']
    reference_trials = pd.read_csv(direct/'selected_trials.csv', usecols=keys, float_precision='round_trip')
    npl_trials = pd.read_csv(npl/'selected_trials.csv', usecols=keys, float_precision='round_trip')
    pd.testing.assert_frame_equal(reference_trials.sort_values('source_row')[keys].reset_index(drop=True),
                                  npl_trials.sort_values('source_row')[keys].reset_index(drop=True))
    direct_map = pd.read_csv(direct/'conditions.csv', float_precision='round_trip').set_index('signed_delta')
    with np.load(direct/'posterior_samples.npz') as draws:
        gamma = draws['gamma']
        omega = draws['omega']
        assert gamma.shape == (10000, 10) and omega.shape == (10000,)
        direct_map['gamma_direct'] = gamma.mean(axis=0)[direct_map.condition_index]
        direct_map['gamma_direct_lo'], direct_map['gamma_direct_hi'] = np.quantile(
            gamma[:, direct_map.condition_index], [.025, .975], axis=0)
        direct_map['omega_direct'] = omega.mean()
        direct_map['omega_direct_lo'], direct_map['omega_direct_hi'] = np.quantile(omega, [.025, .975])
    with np.load(npl/'posterior_samples.npz') as samples:
        draws = {k: samples[k] for k in visual.NAMES}
    means = {k: a.mean() for k, a in draws.items()}

    for level in levels:
        observed = saved[(saved.Group == group) & (saved.ASL_cd == level)].sort_values('signed_delta')
        d = observed.signed_delta.to_numpy()
        indices = np.abs(grid[:, None]-d).argmin(axis=0)
        np.testing.assert_allclose(grid[indices], d, atol=1e-14)
        right = (level-visual.OFFSET) * 10**(grid/20)
        left = (level-visual.OFFSET) * 10**(-grid/20)
        np.testing.assert_allclose(left[indices]+visual.OFFSET, observed.L, atol=1e-12, rtol=0)
        np.testing.assert_allclose(right[indices]+visual.OFFSET, observed.R, atol=1e-12, rtol=0)
        centers = evidence(means, left, right)
        sampled = joint_curves(draws, left, right)
        curve = pd.DataFrame(dict(Group=group, ASL_cd=level, signed_delta=grid))
        points = observed[['Group','ASL_cd','signed_delta','n']].copy()
        for k, center, sample in zip(['gamma','omega'], centers, sampled):
            curve[k] = np.asarray(center)
            curve[k+'_lo'], curve[k+'_hi'] = np.quantile(sample, [.025, .975], axis=0)
            for dest, source in [('', '_at_mean_params'), ('_lo', '_q025'), ('_hi', '_q975')]:
                values = curve[k+dest].to_numpy()[indices]
                np.testing.assert_allclose(values, observed[k+source], atol=1e-12, rtol=1e-12)
                points[k+'_npl'+dest] = values
                points[k+'_direct'+dest] = direct_map.loc[d, k+'_direct'+dest].to_numpy()
            points[k+'_npl_minus_direct'] = points[k+'_npl'] - points[k+'_direct']
        trajectories.append(curve)
        measurements.append(points)
    a, b = trajectories[-2:]
    np.testing.assert_allclose(a[['gamma','gamma_lo','gamma_hi']], b[['gamma','gamma_lo','gamma_hi']], atol=1e-12)
    # The level effect is common to all signed differences within each draw.
    level_ratio = (levels[1]-visual.OFFSET)/(levels[0]-visual.OFFSET)
    percent_change = 100*(level_ratio**(draws['rate_lambda']*(1-draws['rate_norm_l']))-1)
    at_means = 100*(b.omega.iloc[0]/a.omega.iloc[0]-1)
    low, high = np.quantile(percent_change, [.025, .975])
    level_changes.append(dict(Group=group, omega_percent_change=at_means, q025=low, q975=high))
    print(f'{group}, Omega at ASL 40 vs 20: {at_means:+.2f}% (95% interval {low:+.2f} to {high:+.2f}%)')
points = pd.concat(measurements, ignore_index=True)
curves = pd.concat(trajectories, ignore_index=True)
assert len(points) == 40 and points.n.sum() == 11344
points.to_csv(output/(stem+'.csv'), index=False, float_format='%.17g')
pd.DataFrame(level_changes).to_csv(output/'omega_level_changes.csv', index=False, float_format='%.17g')

# %% Matched scales across groups; actual stimulus positions, no horizontal offsets.
plt.rcParams.update({'font.size': 11, 'axes.spines.right': False, 'axes.spines.top': False,
                     'axes.grid': False, 'pdf.fonttype': 42, 'savefig.facecolor': 'white'})
fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.45), sharex=True, sharey='col')
fig.subplots_adjust(left=.105, right=.97, bottom=.095, top=.77, wspace=.23, hspace=.35)
fig.suptitle('Human visual RT  |  NPL + alpha and direct Gamma–Omega fits', y=.973, fontsize=18)
for row, group in enumerate(groups):
    group_curve = curves[curves.Group == group]
    at20 = group_curve[group_curve.ASL_cd == 20]
    ref = points[(points.Group == group) & (points.ASL_cd == 20)]
    gamma_ax, omega_ax = axes[row]
    gc = group_colors[group]
    gamma_ax.plot(at20.signed_delta, at20.gamma, color=gc, lw=2.15)
    gamma_ax.errorbar(ref.signed_delta, ref.gamma_direct,
        yerr=[ref.gamma_direct-ref.gamma_direct_lo, ref.gamma_direct_hi-ref.gamma_direct],
        fmt='o', color=direct_color, mfc='white', ms=5, lw=1, capsize=2.5, zorder=5)
    for level in levels:
        line = group_curve[group_curve.ASL_cd == level]
        color = asl_colors[level]
        omega_ax.plot(line.signed_delta, line.omega, color=color, lw=2.15)
    shared = ref.iloc[0]
    omega_ax.hlines(shared.omega_direct, -2, 2, color=direct_color, ls=':', lw=1.6)
    omega_ax.errorbar(0, shared.omega_direct,
        yerr=[[shared.omega_direct-shared.omega_direct_lo], [shared.omega_direct_hi-shared.omega_direct]],
        fmt='o', color=direct_color, mfc='white', ms=5, lw=1, capsize=3, zorder=5)
    gamma_ax.set_title(f'{group}  ·  Gamma', loc='left', color=gc, weight='semibold', fontsize=14)
    omega_ax.set_title(f'{group}  ·  Omega', loc='left', color=gc, weight='semibold', fontsize=14)
    gamma_ax.set_ylabel('Gamma')
    omega_ax.set_ylabel('Omega (s⁻¹)')
    for ax in axes[row]:
        ax.set(xlim=(-2.12, 2.12), xticks=[-2, -1, 0, 1, 2])
        if row == 1: ax.set_xlabel('Signed brightness difference ΔdB (right − left)')
handles = [Line2D([], [], marker='o', mfc='white', color=direct_color, ls='', label='Direct fit · posterior mean'),
    Line2D([], [], ls=':', lw=1.6, color=direct_color, label='Direct fit · shared Omega'),
    Line2D([], [], lw=2.15, color=asl_colors[20], label='NPL + α Omega · ASL 20 cd/m²'),
    Line2D([], [], lw=2.15, color=asl_colors[40], label='NPL + α Omega · ASL 40 cd/m²')]
fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.51,.926), frameon=False,
           ncol=2, columnspacing=2.2, handlelength=3.0, fontsize=10)
fig.text(.51, .831, 'The Gamma curve represents both ASLs. Vertical bars show 95% variational intervals for the direct fit.',
         ha='center', fontsize=10)
for ext in ['png', 'pdf']:
    fig.savefig(output/(stem+'.'+ext), dpi=180)
plt.close(fig)
print(output)
