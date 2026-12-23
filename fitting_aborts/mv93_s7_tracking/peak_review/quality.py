# %% MV93 S7. Replay the lab's selector and confidence audit on raw hp-c, measure retained motion separately.
import hashlib
import itertools
from pathlib import Path
import sys
import os
import numpy as np
import pandas as pd

lab = Path(os.environ.get("MV93_LAB_CODE", "/mnt/disk2/dlc_rats_tracking/cluster_job"))
sys.dont_write_bytecode = True
sys.path.insert(0, str(lab))
import audit_dlc_confidence as audit
from select_viewer_trials import clean

root = Path(os.environ['MV93_RUN'])
release = root/'recovery/extension/final_pass'
dest = root/'peak_review/reports'
dest.mkdir(exist_ok=True, parents=True)
scripts = ['score_viewer_candidates.py', 'select_viewer_trials.py', 'audit_dlc_confidence.py', 'compare_crop_retrack.py']
(dest/'lab_scripts.sha256').write_text(''.join(f"{hashlib.sha256((lab/f).read_bytes()).hexdigest()}  {lab/f}\n" for f in scripts))
idx = pd.read_csv(release/'trial_index.csv').set_index('trial')
assert len(idx)==8424 and idx.has_motion.sum()==8279
meta = ['trial','session','frame0','counter','sound_ms','exit_ms','gap_before']
raw = [f'dlc_hp-{k}_{x}' for k in 'clr' for x in ('x','y','score')]
f = pd.read_csv(root/'all/frames.csv.gz',usecols=meta+raw)
f = f[f.frame0.between(f.trial.map(idx.reference_frame0),f.trial.map(idx.exit_last_frame0))].copy()
p = pd.read_csv(release/'movement_paths.csv.gz')
f = f.merge(p[['trial','frame0','dx_from_reference','dy_from_reference']], on=['trial','frame0'],how='left',validate='1:1')
pos = pd.read_csv(release/'center_paths.csv.gz',usecols=['trial','frame0','x','y'])
f = f.merge(pos,on=['trial','frame0'],how='left',validate='1:1')
for side in ('left','right'):
    q = pd.read_csv(release/f'{side}_fitting_paths.csv.gz',usecols=['trial','frame0','x','y'])
    f = f.merge(q.rename(columns={'x':side+'_x','y':side+'_y'}),on=['trial','frame0'],how='left',validate='1:1')
f = f.sort_values(['trial','frame0'])
sizes = f.groupby('trial').size()
assert sizes.eq(idx.exit_last_frame0-idx.reference_frame0+1).all()
assert set(f[f.dx_from_reference.notna()].trial)==set(idx.index[idx.has_motion])
assert audit.DEFAULT_THRESHOLD==.5 and audit.DEFAULT_WINDOW==3
observed = audit.BodypartColumns('hp-c',0,1,2)

# %% The lab computes both quantities only on windows of at least five frames.
def motion(points):
    steps = np.diff(points,axis=0)
    longest = np.linalg.norm(steps,axis=1).max()
    if len(points)<5:
        return longest,np.nan,np.nan
    jitter = np.linalg.norm(np.diff(steps,axis=0),axis=1).mean()
    flips = ((steps[:-1]*steps[1:]).sum(axis=1)<0).mean()
    return longest,jitter,flips

def proximity(points):
    # 15 px proximity adapts the lab's nose/eye check. Reciprocal jumps are a separate project diagnostic.
    near = False
    swap = False
    for a,b in itertools.combinations(points,2):
        near |= bool((np.linalg.norm(a-b,axis=1)<15).any())
        swap |= bool(((np.linalg.norm(np.diff(a,axis=0),axis=1)>40)&
                      (np.linalg.norm(np.diff(b,axis=0),axis=1)>40)&
                      (np.linalg.norm(a[1:]-b[:-1],axis=1)<=20)&
                      (np.linalg.norm(b[1:]-a[:-1],axis=1)<=20)).any())
    return near,swap

def at_edge(xy):
    return bool(((xy<20)|(xy>[680,480])).any())

values = ['trial','session','frame0','counter','sound_ms','exit_ms']+raw+['dx_from_reference','dy_from_reference','x','y','left_x','left_y','right_x','right_y']
rows=[]
counts = ['low_like_frames','low_runs','isolated_runs','quick_recovery_runs','sustained_runs','unrecovered_runs']
for t,a in zip(sizes.index,np.split(f[values].to_numpy(float),np.cumsum(sizes.values)[:-1])):
    assert (a[:,0]==t).all()
    raw_c = a[:,6:9]
    l = raw_c[:,2]
    row = dict(trial=t,n=len(a),raw_low06=(l<.6).mean(),raw_median_score=np.median(l),raw_edge=at_edge(raw_c[:,:2]))
    gap = bool((np.diff(a[:,3])!=1).any() or (np.diff(a[:,4])>13).any() or a[-1,5]<-13)
    row['clock_ok'] = not gap
    if not gap:
        assert np.isfinite(raw_c).all()
        record,events = audit.analyze_bodypart(raw_c.astype(str).tolist(),observed,audit.DEFAULT_THRESHOLD,audit.DEFAULT_WINDOW,
                                               f'MV93_{int(a[0,1])}',f'frames.csv.gz#trial={t}')
        row.update({name:record[name] for name in counts})
        row['longest_low_run'] = max([e.run_length for e in events],default=0)
        row['raw_step'],row['raw_jitter'],row['raw_reversal'] = motion(raw_c[:,:2])
        row['raw_near'],row['raw_swap'] = proximity([a[:,k:k+2] for k in [6,9,12]])
        # Match the scorer's CSV precision and the selector's comparison operators.
        row['raw_clean'] = clean(dict(status='ok',session_key=record['session_key'],near_edge=str(int(row['raw_edge'])),
                                      frac_lt06=round(float(row['raw_low06']),3),max_step_px=round(float(row['raw_step']),1)))
        if np.isfinite(a[:,15:17]).all():
            row['final_step'],row['final_jitter'],row['final_reversal'] = motion(a[:,15:17])
            row['max_motion_diff'] = np.linalg.norm(a[:,15:17]-(raw_c[:,:2]-raw_c[0,:2]),axis=1).max()
        if np.isfinite(a[:,17:19]).all():
            row['final_edge'] = at_edge(a[:,17:19])
        if np.isfinite(a[:,17:23]).all():
            row['final_near'],row['final_swap'] = proximity([a[:,k:k+2] for k in [17,19,21]])
    rows.append(row)
d = idx[['session','rt_ms','rt_band','has_motion','has_center','tier','method','audit_flag','camera_exclusion']].join(pd.DataFrame(rows).set_index('trial'))
assert d.clock_ok.eq(~d.camera_exclusion).all()
assert d.final_step.notna().equals(d.has_motion)
assert d.final_edge.notna().equals(d.has_center)
assert d.final_step.max()<=40.00001
d['raw_clean'] = d.raw_clean.astype('boolean')
d.to_csv(dest/'trial_quality.csv')
results=[]
for name,group in [('mapped_clock_ok',d[d.clock_ok]),('retained',d[d.has_motion]),('centers',d[d.has_center]),*d[d.has_motion].groupby('rt_band')]:
    valid=group[group.final_jitter.notna() & group.raw_jitter.notna()]
    results.append(dict(group=name,n=len(group),raw_clean=int(group.raw_clean.sum()),over_low=(group.raw_low06.round(3)>.1).sum(),
        raw_edge=group.raw_edge.sum(),raw_jump=(group.raw_step.round(1)>=40).sum(),raw_near=group.raw_near.sum(),raw_swap=group.raw_swap.sum(),
        sustained=(group.sustained_runs>0).sum(),low_at_end=(group.unrecovered_runs>0).sum(),
        any_low05=(group.low_like_frames>0).sum(),paired_jitter_n=len(valid),median_raw_jitter=valid.raw_jitter.median(),
        median_final_jitter=valid.final_jitter.median(),median_raw_reversal=valid.raw_reversal.median(),
        median_final_reversal=valid.final_reversal.median(),final_steps=group.final_step.count(),final_jump=(group.final_step>=40).sum(),
        final_centers=group.final_edge.count(),final_edge=group.final_edge.sum(),final_three=group.final_near.count(),
        final_near=group.final_near.sum(),final_swap=group.final_swap.sum()))
summary=pd.DataFrame(results)
summary.to_csv(dest/'quality_summary.csv',index=False)
print(summary.round(3).to_string(index=False))
