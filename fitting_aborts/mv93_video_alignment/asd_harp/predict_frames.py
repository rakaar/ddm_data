# %% Fit on behavioral times and camera data only. No Harp frame column or pulse log is read.
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# %% ASD0018, session 41, 1 December 2025
root = Path('/mnt/disk2/ASD_rats_sleap_training/sleap_run/cntnap2')
session = root/'ASD0018/251201'
here = Path(__file__).resolve().parent
out = here/'outputs'
out.mkdir(exist_ok=True)
seed, n_test = 20261221, 100
cols = ['trial','trial_start','cnp_time','cnp_start','rt_start','mt_start','timed_mt']
log = pd.read_csv(session/'out_ASD0018_251201.csv',usecols=cols,float_precision='round_trip')
log = log.sort_values('trial').reset_index(drop=True)
assert log.trial.is_unique
entry = log.trial_start + log.cnp_time
assert np.allclose(entry,log.cnp_start,rtol=0,atol=1e-6,equal_nan=True)
log['cnp_start'] = entry
log['mt_end'] = log.mt_start + log.timed_mt
events = ['trial_start','cnp_start','rt_start','mt_start','mt_end']
relative = log[events] - log.trial_start.min()
y = relative.cnp_start.to_numpy()
eligible = np.flatnonzero(np.isfinite(y))
rng = np.random.default_rng(seed)
test = rng.choice(eligible,n_test,replace=False)
train = np.setdiff1d(eligible,test)
folds = [test,*np.array_split(rng.permutation(train),7)]
assert len(np.unique(np.concatenate(folds))) == len(eligible)
cam = pd.read_csv(session/'cam_metadata_123006.csv',header=None,names=['ns','id','gpio'])
assert (np.diff(cam.id)==1).all()
t = (cam.ns.to_numpy() - cam.ns.iloc[0])/1e9
assert (np.diff(t)>0).all()
delta = np.diff(cam.gpio)
entry_frames = np.flatnonzero(delta==-1)+1
entry_sec = t[entry_frames]

# %% The same four-interval search and refits as ../audit.py. The optional guard
# applies the first 200 ms tolerance to initial offsets around their median.
def fit_clock(x, anchors, guard):
    dx = np.lib.stride_tricks.sliding_window_view(np.diff(x),4)
    dy = np.lib.stride_tricks.sliding_window_view(np.diff(anchors),4)
    dist, j = cKDTree(dy).query(dx,p=np.inf)
    seeds = np.flatnonzero(dist<.040)
    report = dict(anchors=len(anchors), edges=len(x), sequences=len(seeds),
                  usable=False, reason='fewer than two matching gap sequences')
    if len(seeds)<2:
        return report
    pairs = np.unique([(i+h,j[i]+h) for i in seeds for h in range(5)],axis=0)
    xx, yy = x[pairs[:,0]], anchors[pairs[:,1]]
    offsets = yy-xx
    keep = abs(offsets-np.median(offsets))<.200 if guard else np.ones(len(xx),bool)
    report.update(initial_pairs=len(xx), retained_pairs=int(keep.sum()),
                  min_offset_s=offsets.min(),max_offset_s=offsets.max())
    if keep.sum()<5:
        report['reason'] = 'insufficient consistent anchors'
        return report
    slope, offset = np.polyfit(xx[keep],yy[keep],1)
    for tolerance in [.200,.060,.025]:
        z = x*slope+offset
        idx = abs(z[:,None]-anchors[None,:]).argmin(axis=1)
        good = abs(anchors[idx]-z)<tolerance
        if good.sum()<4:
            break
        slope, offset = np.polyfit(x[good],anchors[idx[good]],1)
    error = anchors[idx]-(x*slope+offset)
    used = abs(error)<=.025
    # The original MV93 holdout script requires >50 matches and distinct ordered anchors.
    usable = used.sum()>50 and np.all(np.diff(idx[used])>0)
    report.update(slope=slope,offset_s=offset,matches=int(used.sum()),usable=bool(usable),
                  reason='accepted' if usable else 'insufficient distinct ordered matches')
    return report

# %% Compare the literal original rule, entry-only decoding, and the guarded fit.
diagnostics = []
for rule,x in [('all_changes',t[np.flatnonzero(delta!=0)+1]),('entry_only',entry_sec)]:
    diagnostics.append(dict(rule=rule,fold=1,**fit_clock(x,y[train],False)))
rows=[]
for fold,held in enumerate(folds,1):
    fit = fit_clock(entry_sec,y[np.setdiff1d(eligible,held)],True)
    diagnostics.append(dict(rule='guarded_entry',fold=fold,**fit))
    assert fit['usable'],fit
    slope,offset = fit['slope'],fit['offset_s']
    block = pd.DataFrame(dict(fold=fold,trial=log.trial.iloc[held].to_numpy()))
    for event in events:
        # Primary prediction matches the MV93 nearest-frame convention. Also keep
        # the first frame at/after the mapped time as a fixed rounding comparison.
        target = (relative[event].to_numpy()[held]-offset)/slope
        good = np.isfinite(target)
        q = target[good]
        i = t.searchsorted(q)
        assert np.all((i>0)&(i<len(t)))
        nearest = np.where(q-t[i-1]<=t[i]-q,i-1,i)
        block.loc[good,event+'_pred'] = nearest+1  # ASD exports use one-based frame numbers.
        block.loc[good,event+'_forward'] = i+1
        if event=='cnp_start':
            k = abs(entry_sec[:,None]-q[None,:]).argmin(axis=0)
            block['entry_edge_frame'] = entry_frames[k]+1
            block['entry_edge_residual_ms'] = (entry_sec[k]-q)*slope*1000
            block['pred_camera_s'] = q
    rows.append(block)
pred = pd.concat(rows,ignore_index=True)
pred.insert(0,'draw',np.arange(1,len(pred)+1))
pred.to_csv(out/'predictions.csv',index=False)
pd.DataFrame(diagnostics).to_csv(out/'fits.csv',index=False)
print(pd.DataFrame(diagnostics).round(7).to_string(index=False))

# %% Negative controls. Score other distinct camera logs using only the 693 anchors.
# ASD0012/251128 duplicates the ASD0016 camera log, so include it only once.
files = ['ASD0016/251128','ASD0018/251201','ASD0019/251130','ASD0021/251128','ASD0022/251128']
controls=[]
for name in files:
    path = root/name
    camera_csv = next(path.glob('cam_metadata_*.csv'))
    data = pd.read_csv(camera_csv,header=None,names=['ns','id','gpio'])
    times = (data.ns.to_numpy()-data.ns.iloc[0])/1e9
    x = times[np.flatnonzero(np.diff(data.gpio)==-1)+1]
    controls.append(dict(recording=name,**fit_clock(x,y[train],True)))
pd.DataFrame(controls).to_csv(out/'camera_controls.csv',index=False)
print(pd.DataFrame(controls)[['recording','sequences','usable','reason']].to_string(index=False))

# %% Compare old and guarded initial fits on identical inputs for every named MV93 S7 AVI.
base = here.parent
m = pd.read_csv(base/'outputs/s7_trial_video_map.csv')
omit = pd.read_csv(base/'outputs/s7_check_100.csv').trial
old = pd.read_csv(base/'outputs/validation_clocks.csv').set_index('filename')
metadata = {a['file']:a for a in map(json.loads,(base/'inputs/camera.jsonl').read_text().splitlines())}
comparison=[]
for f,previous in old.iterrows():
    s = m.loc[m.filename==f,'session'].iloc[0]
    group = m.loc[(m.session==s)&~m.trial.isin(omit)]
    anchors = (group.start_rel_s+group.time_to_CNP).dropna().to_numpy()
    a = metadata[f]
    x = np.asarray(a['edges0'][1:])[:,1]
    orig = fit_clock(x,anchors,False)
    robust = fit_clock(x,anchors,True)
    assert orig['usable'] and robust['usable']
    ends = np.array([0,a['span']])
    orig_s = orig['slope']*ends+orig['offset_s']
    robust_s = robust['slope']*ends+robust['offset_s']
    previous_s = previous.slope*ends+previous.offset_s
    comparison.append(dict(filename=f,original_matches=orig['matches'],guarded_matches=robust['matches'],
                  pairs_removed=robust['initial_pairs']-robust['retained_pairs'],
                  max_clock_change_ms=max(abs(robust_s-orig_s))*1000,
                  max_vs_saved_clock_ms=max(abs(robust_s-previous_s))*1000))
compare = pd.DataFrame(comparison)
compare.to_csv(out/'mv93_clock_check.csv',index=False)
print(compare.iloc[:,1:].agg(['min','max','sum']).to_string())
