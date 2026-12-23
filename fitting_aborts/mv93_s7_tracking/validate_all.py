# %% Independent checks of the exact full-run trial and frame populations.
from pathlib import Path
import gzip, json, os
import numpy as np
import pandas as pd

root = Path(os.environ['MV93_RUN'])
out = root/'all'
m = pd.read_csv(root/'manifest.csv')
s = pd.read_csv(out/'trials.csv')
f = pd.read_csv(out/'frames.csv.gz')
prior = pd.read_csv(root/'pilot/trials.csv')
old_frames = pd.read_csv(root/'pilot/frames.csv.gz')
assert m.trial.is_unique and m.trial.equals(s.trial) and len(s)==8424
assert m.session.nunique()==27 and m.filename.nunique()==29
assert len(f)==m.n_frames.sum()==s.frames.sum()==423490
assert (m.session_type.eq(7)&m.animal.eq(93)&m.LED_trial.fillna(0).eq(0)&m.rt_ms.between(0,600)).all()
assert m.eligible.all() and m.choice.equals(s.choice) and m.session.equals(s.session)
assert np.allclose(m.rt_ms,s.rt_ms,rtol=0,atol=.000001)
assert np.array_equal(f.trial.to_numpy(),np.repeat(m.trial.to_numpy(),m.n_frames))
assert not f.duplicated(['trial','frame0']).any()
assert f.reference.sum()==len(s) and f.gap_before.sum()==m.gaps.sum()==3
assert f.path_reason.eq('ok').equals(f.x.notna()) and f.x.notna().equals(f.y.notna())

# Confirm camera times, connectivity, missing values and the actual retained pre-exit interval.
with gzip.open(root/'camera.jsonl.gz','rt') as file:
    times = {h['trial']:h for h in map(json.loads,file)}
valid = f.x.notna().to_numpy()
t = f.sound_ms.to_numpy()
cam = f.counter.to_numpy()
frame = f.frame0.to_numpy()
gap = f.gap_before.to_numpy()
reference = f.reference.to_numpy()
take = np.zeros(len(f),bool)
at_exit,at_last = [],[]
j = 0
for r,b in zip(m.itertuples(),s.itertuples()):
    h = times[r.trial]
    right = j+r.n_frames
    sl = slice(j,right)
    assert np.array_equal(t[sl],h['time_ms']) and np.array_equal(cam[sl],h['counter'])
    assert np.array_equal(frame[sl],np.arange(r.start,r.end))
    assert np.all(np.diff(t[sl])>0) and -100.0001<=t[j]<=0 and 0<=t[right-1]-r.rt_ms<=100.0001
    assert np.argmin(np.abs(t[sl]))+r.start==r.scheduled_sound_nearest_frame
    assert np.array_equal(gap[j+1:right],(np.diff(cam[sl])!=1)|(np.diff(t[sl])>13))
    assert not (gap[j+1:right]&valid[j+1:right]&valid[j:right-1]).any()
    assert np.all(np.diff(np.flatnonzero(valid[sl]))==1)
    start = j+t[sl].searchsorted(0,side='right')-1
    last = j+t[sl].searchsorted(r.rt_ms,side='right')-1
    assert reference[start] and b.anchor_ok==valid[start]
    assert b.usable_total==valid[sl].sum() and b.usable_to_exit==valid[start:last+1].sum()
    assert b.whole_clip==(valid[sl].all() and not r.edge_gap)
    passed = valid[start:last+1].all() and r.rt_ms-t[last]<=13 and not gap[last+1]
    assert b.through_exit==passed and (b.reason=='ok')==passed
    if passed:
        take[start:last+1]=True
    at_exit.append(last)
    at_last.append(right-1)
    j=right
assert valid[take].all() and take.sum()==s.loc[s.through_exit,'to_exit_pairs'].sum()+s.through_exit.sum()
assert np.allclose(f.dx_from_reference.iloc[at_exit].where(s.through_exit.to_numpy()).to_numpy(),s.exit_dx,equal_nan=True)
assert np.allclose(f.dy_from_reference.iloc[at_exit].where(s.through_exit.to_numpy()).to_numpy(),s.exit_dy,equal_nan=True)
for old,new,keys in [(prior,s,['trial']),(old_frames,f,['trial','frame0'])]:
    old = old.sort_values(keys).reset_index(drop=True)
    again = new[new.trial.isin(prior.trial)].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(old,again,check_exact=True)
print('Verified all camera indices and timestamps, path continuity, trial gates, and exact pilot replay.')

# %% The outlet is one record per mapped trial. The separate compact frame export never bridges gaps.
source = ['trial','animal','session_type','LED_trial','response_poke','date','filename','camera_csv',
          'camera_sound_s','clock_slope','CNP_edge_error_ms','scheduled_sound_nearest_frame','start','end']
s = s.merge(m[source],on='trial',validate='1:1')
s['rt_band'] = pd.cut(m.rt_ms,[0,200,350,600],include_lowest=True,labels=['0–200','>200–350','>350–600'])
s['reference_frame0'] = frame[reference]
s['exit_last_frame0'] = frame[at_exit]
s['post_dx_px'] = f.dx_from_reference.to_numpy()[at_last]
s['last_ms_from_exit'] = f.exit_ms.to_numpy()[at_last]
s['reached_last_frame'] = s.post_dx_px.notna()
s['choice_sign_match'] = ((s.choice.eq('right') & s.post_dx_px.gt(0)) |
                          (s.choice.eq('left') & s.post_dx_px.lt(0))).astype('boolean').where(s.reached_last_frame)
s.to_csv(out/'trial_index.csv',index=False,float_format='%.10g')
s[s.through_exit].to_csv(out/'retained_trials.csv',index=False,float_format='%.10g')
s[~s.through_exit].to_csv(out/'interrupted_trials.csv',index=False,float_format='%.10g')
cols = ['trial','session','frame0','sound_ms','exit_ms','reference','x','y','dx_from_reference','dy_from_reference','dlc_hp-c_score']
f.loc[take,cols].to_csv(out/'retained_paths.csv.gz',index=False,float_format='%.6f',compression={'method':'gzip','compresslevel':4})
print('Retained frames including pre-sound reference',take.sum())
print('All',len(s),'reference',s.anchor_ok.sum(),'through exit',s.through_exit.sum(),'whole',s.whole_clip.sum())
print('Direction at final frame',s.choice_sign_match.sum(),'of',s.reached_last_frame.sum(),'zero dx',s.post_dx_px.eq(0).sum())
print('Matched adjacent steps within 5 px',s.matched_5px.sum(),'of',s.to_exit_pairs.sum())
print('Missing clock links',s[s.counter_gaps.gt(0)][['trial','reason','through_exit']].to_string(index=False))
print(s.reason.value_counts())
