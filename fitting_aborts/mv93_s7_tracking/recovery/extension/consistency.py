# %% Locate hardware separately at both ends, then compare whole, unsmoothed image trajectories.
from video import np,pd,out,cv2
from features import follow
from concurrent.futures import ProcessPoolExecutor
import time,sys
dest = out/'recovery'/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
s = pd.read_csv(out/'recovery/screen.csv').set_index('trial')
f = pd.read_csv(dest/'inference.csv.gz')
assert len(f)==65214 and not f.duplicated(['trial','frame0']).any()
f['old_tier'] = f.trial.map(split.old_tier)
meta = pd.read_csv(out/'all/frames.csv.gz',usecols=['trial','frame0','gap_before','dlc_hp-c_x','dlc_hp-c_y','dlc_hp-c_score'])
f = f.merge(meta,on=['trial','frame0'],validate='1:1')
orig = pd.read_csv(out/'recovery/review_only_paths.csv.gz')
previous = {t:g[['x','y']].to_numpy() for t,g in orig.groupby('trial')}
d = pd.read_csv(out/'recovery/trial_decisions.csv').set_index('trial')
checks = pd.concat([pd.read_csv(out/'recovery'/(k+'_checks.csv')) for k in ['optical','precheck','template']]).drop_duplicates('trial',keep='last').set_index('trial')
seeded = checks.index[checks.seed.isin(['base','image_pre','template','wide']) & ~checks.control]
groups = {t:g for t,g in f.groupby('trial',sort=False)}
def distance(a,b):
    return np.linalg.norm(a-b,axis=-1)
def check_path(t):
    g = groups[t]
    raw = np.load(dest/'clips'/f'{t}.npy')
    n = len(g)
    assert len(raw)==n and g.frame0.iloc[0]==s.at[t,'reference_frame0'] and g.frame0.iloc[-1]==s.at[t,'exit_last_frame0']
    row = dict(trial=t,n=n,role=split.at[t,'role'],shortlist=split.at[t,'shortlist'],status='camera_gap')
    if not s.at[t,'exit_covered'] or g.gap_before.iloc[1:].any() or s.at[t,'reference_ms'] < -13:
        return row,[]
    a = g[['A_x','A_y']].to_numpy()
    b = g[['B_x','B_y']].to_numpy()
    mid = (a+b)/2
    raw_dlc = g[['dlc_hp-c_x','dlc_hp-c_y']].to_numpy()
    # Existing verified seeds are preserved for rejected trials. Controls are reconstructed from pixels only.
    anchor = mid[0]
    row['seed'] = 'dual_locator'
    if t in seeded:
        anchor = checks.loc[t,['anchor_x','anchor_y']].to_numpy(float)
        row['seed'] = checks.at[t,'seed']
    row['seed_distance'] = distance(anchor,mid[0])
    row['end_ab'] = g.ab.iloc[-1]
    row['start_ab'] = g.ab.iloc[0]
    row['max_ab'] = g.ab.max()
    row['min_mass'] = g.mass.min()
    row['max_flip'] = g.flip.max()
    if t in previous:
        p = previous[t]
        fq = np.full((n,2),np.nan)
    else:
        p,fq = follow(raw,anchor)
    r,rq = follow(raw[::-1],mid[-1])
    row.update(fwd=len(p),rev=len(r))
    if min(len(p),len(r))<n:
        row['status']='motion_stop'
        return row,[]
    r = r[::-1]
    dq = rq[::-1]
    divergence = distance(p,r)
    relative = distance(p-p[0],r-r[0])
    err = distance(p,mid)
    ab = g.ab.to_numpy()
    confidence = (g.mass.to_numpy()>=.70)&(g.flip.to_numpy()<=10)&(ab<=10)
    support = (confidence & (err<=10))
    row.update(max_abs=divergence.max(),max_rel=relative.max(),max_detector=err.max(),
               median_detector=np.median(err),frac_supported=support.mean(),max_raw=distance(p,raw_dlc).max(),
               first_ok=support[0],last_ok=support[-1])
    if divergence.max()>10 or relative.max()>4:
        row['status']='reverse_disagrees'
    elif not (support[0] and support[-1] and support.mean()>=.90 and err.max()<=20 and ab.max()<=20):
        row['status']='appearance_disagrees'
    else:
        row['status']='passed'
    points = [(t,frame,*xy,*back,dd,rr,ee,bool(ok),fwd[0],rev[0]) for frame,xy,back,dd,rr,ee,ok,fwd,rev in
              zip(g.frame0,p,r,divergence,relative,err,support,fq,dq)]
    return row,points

# %% Save all statuses, even when a complete measured trajectory was rejected.
now = time.monotonic()
rows,points = [],[]
with ProcessPoolExecutor(7) as pool:
    for row,path in pool.map(check_path,groups,chunksize=4):
        rows.append(row)
        points.extend(path)
        if len(rows)%250==0:
            print(len(rows),round(time.monotonic()-now,1),flush=True)
d = pd.DataFrame(rows)
d.to_csv(dest/'checks.csv',index=False)
p = pd.DataFrame(points,columns=['trial','frame0','x','y','reverse_x','reverse_y','difference','relative_difference','model_distance','supported','forward_corr','reverse_corr'])
p.to_csv(dest/'measured.csv.gz',index=False)
print(pd.crosstab(d.role,d.status).to_string())
print(pd.crosstab(d.trial.map(pd.read_csv(out/'recovery/trial_decisions.csv').set_index('trial').decision),d.status).to_string())
print('shortlist',d[d.shortlist].status.value_counts())
