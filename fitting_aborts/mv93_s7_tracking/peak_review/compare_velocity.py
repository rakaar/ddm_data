# %% Headpiece stability on the same recorded samples in each model.
# Inputs come from compare_models.py. Outputs stay outside the source checkout.
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(os.environ['MV93_COMPARE_ROOT'])
dest = root / 'velocity'
dest.mkdir(exist_ok=True)
tasks = json.loads((root / 'tasks.json').read_text())
models = ['dlc', 'sleap']
assert len(tasks) == 200 and all(
    json.loads((root / f'{m}_names.json').read_text())[0] == 'hp-c' for m in models
)

# %% segment_RT.m uses a weighted cubic Savitzky–Golay filter, length nine.
# Reconstruct its center coefficients by solving the weighted polynomial fit.
u = np.arange(-4, 5)
design = np.vander(u, 4, increasing=True)
weights = np.linalg.solve(2 * np.eye(9) - np.eye(9, k=-1) - np.eye(9, k=1), np.ones(9))
kernel = np.linalg.solve(design.T @ (weights[:, None] * design), design.T * weights)[0]
assert np.allclose(kernel * 429, [-27, 8, 63, 108, 125, 108, 63, 8, -27])
frames, trials = [], []
for task in tasks:
    trial = task['id']
    ms = np.array(task['ms'])
    n = len(ms)
    dt = np.diff(ms)
    assert np.all(dt > 0) and n == task['end'] - task['start']
    gaps = dt > 1.5 * np.median(dt)
    pos = np.stack([np.load(root / m / f'{trial}.npz')['points'][:, 0, :2] for m in models], axis=1).astype(
        float
    )
    smooth = np.full_like(pos, np.nan)
    windows = np.lib.stride_tricks.sliding_window_view(pos, 9, axis=0)
    # No point beyond a window edge, inside a dropout, or across missing measurements.
    smooth[4:-4] = windows @ kernel
    smooth[4:-4][np.lib.stride_tricks.sliding_window_view(gaps, 8).any(axis=1)] = np.nan
    frame = pd.DataFrame(
        dict(
            trial=trial,
            band=task['band'],
            frame0=np.arange(task['start'], task['end']),
            ms=ms,
            camera_gap_before=np.r_[False, gaps],
        )
    )
    for prefix, coords in [('', pos), ('fit_', smooth)]:
        vel = np.full_like(coords, np.nan)
        vel[1:] = np.diff(coords, axis=0) * 1000 / dt[:, None, None]
        vel[1:][gaps] = np.nan
        for j, m in enumerate(models):
            for k, axis in enumerate('xy'):
                frame[prefix + m + '_' + axis + '_px'] = coords[:, j, k]
                frame[prefix + m + '_v' + axis + '_px_s'] = vel[:, j, k]
    frames.append(frame)

    # %% Adapt compare_crop_retrack.py jitter to the headpiece, keeping matched triples.
    # A missing coordinate in either tracker excludes that step/triple from BOTH comparisons.
    for phase, start, stop in [
        ('full', 0, n),
        ('sound_to_exit', len(task['preMs']), task['exitFrame'] + 1),
        ('exit_to_choice', task['exitFrame'], n),
    ]:
        delta = np.diff(pos[start:stop], axis=0)
        valid = np.isfinite(delta).all(axis=(1, 2)) & ~gaps[start : stop - 1]
        triples = valid[1:] & valid[:-1]
        jitter = np.linalg.norm(np.diff(delta, axis=0), axis=-1)[triples]
        speed = np.linalg.norm(delta[valid], axis=-1) * 1000 / dt[start : stop - 1][valid, None]
        result = dict(
            trial=trial,
            band=task['band'],
            phase=phase,
            frames=stop - start,
            paired_steps=int(valid.sum()),
            paired_triples=int(triples.sum()),
        )
        for j, m in enumerate(models):
            result[m + '_jitter_px_frame2'] = (
                jitter[:, j].mean() if len(jitter) and stop - start >= 5 else np.nan
            )
            result[m + '_peak_px_s'] = speed[:, j].max() if len(speed) else np.nan
            result[m + '_max_step_px'] = (
                np.linalg.norm(delta[valid, j], axis=-1).max() if len(speed) else np.nan
            )
        trials.append(result)

# %% One mean per trial, then the median across those trials. The 40 px check flags inspection candidates.
data = pd.concat(frames, ignore_index=True)
scores = pd.DataFrame(trials)
assert len(data) == 25293 and data.camera_gap_before.sum() == 1
data.to_csv(dest / 'headpiece_frames.csv', index=False)
scores.to_csv(dest / 'headpiece_trials.csv', index=False)
for phase, group in scores.groupby('phase'):
    print(phase, 'paired steps', group.paired_steps.sum(), 'paired triples', group.paired_triples.sum())
    for m in models:
        jitter = group[m + '_jitter_px_frame2']
        print(
            m,
            'trials',
            jitter.count(),
            'median jitter',
            jitter.median(),
            'median peak speed',
            group[m + '_peak_px_s'].median(),
            'trials with >=40px jump',
            sum(group[m + '_max_step_px'] >= 40),
        )
    print('Lower jitter DLC', sum(group.dlc_jitter_px_frame2 < group.sleap_jitter_px_frame2))

# %% Compare peak speeds on the same intervals for both models and both processing options.
speeds = pd.DataFrame({
    name: np.hypot(data[name + '_vx_px_s'], data[name + '_vy_px_s'])
    for name in ('dlc', 'fit_dlc', 'sleap', 'fit_sleap')
}).dropna()
peaks = speeds.groupby(data.trial).max()
print('Paired raw and fitted intervals', len(speeds), 'trials', len(peaks))
print('Median of trial peak speeds (px/s)', peaks.median().to_dict())
