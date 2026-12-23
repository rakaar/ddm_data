# %% Test movement recovery and failure handling, then audit real trial coverage and available references.
import os, json
from pathlib import Path
from video import np, pd, cv2, out, read_clip, trials, clip_path
from motion import track, patch_motion

pilot = out/'pilot'
s = pd.read_csv(pilot/'trials.csv').set_index('trial')
f = pd.read_csv(pilot/'frames.csv.gz')
assert s.index.is_unique and len(s)==163 and not f.duplicated(['trial','frame0']).any()
assert set(s.index)==set(trials('pilot').trial)
assert f.groupby('trial').size().eq(s.frames.sort_index()).all()
for t,g in f.groupby('trial'):
    ok = g.path_reason.eq('ok')
    assert (ok==g.x.notna()).all() and (ok==g.y.notna()).all()
    assert g.reference.sum()==1 and g.sound_ms.is_monotonic_increasing
    assert (np.diff(g.frame0)==1).all()
    assert (np.diff(g[ok].frame0)==1).all()
    assert g.sound_ms.min()>=-100.0001 and g.exit_ms.max()<=100.0001
    assert g.loc[g.reference,'sound_ms'].iat[0]==g[g.sound_ms<=0].sound_ms.max()
    assert g[g.exit_ms<=0].x.notna().iloc[-1]==s.loc[t,'through_exit']
    assert np.array_equal(ok.to_numpy(),g.dx_from_reference.notna().to_numpy())

# %% Test subpixel recovery at real onset textures under known translations and brightness change.
errors = []
jitters = []
for r in trials('test').itertuples():
    g = f[f.trial==r.trial].reset_index(drop=True)
    k = g.index[g.reference].item()
    raw = read_clip(r)
    point = g.loc[k,['dlc_hp-c_x','dlc_hp-c_y']].to_numpy(float)
    for dx,dy in [(0.,0.),(.75,-.5),(-2.5,1.25),(6.,-4.)]:
        mat = np.float32([[1,0,dx],[0,1,dy]])
        target = cv2.warpAffine(raw[k],mat,(700,500),borderMode=cv2.BORDER_REFLECT)
        target = cv2.convertScaleAbs(target,alpha=.90,beta=5)
        fit = patch_motion(raw[k],target,point)
        errors.append(dict(trial=r.trial,dx=dx,dy=dy,px=np.nan if fit is None else np.linalg.norm(fit[0]-[dx,dy])))
    # Freeze the actual image while supplying noisy positions. A counter gap or large jump must end the track.
    if len(jitters)<5 and 30<point[0]<670 and 30<point[1]<470:
        ts = np.arange(-8,10)*8.333-1
        images = np.repeat(raw[k:k+1],len(ts),axis=0)
        centers = np.tile(np.r_[point,.8],(len(ts),1))
        centers[:,0]+=np.sin(np.arange(len(ts)))*1.5
        counter = np.arange(len(ts))
        res = track(images,centers,ts,counter)
        assert np.isfinite(res['x']).all() and np.nanmax(abs(res['dx_from_reference']))<.10
        counter[12:]+=1
        dropped = track(images,centers,ts,counter)
        assert np.isfinite(dropped['x'][11]) and np.isnan(dropped['x'][12:]).all()
        centers[12,0]+=80
        jump = track(images,centers,ts,np.arange(len(ts)))
        assert np.isnan(jump['x'][12:]).all() and jump['path_reason'][12]=='dlc_jump'
        assert np.isnan(track(np.zeros_like(images),centers,ts,counter)['x']).all()
        jitters.append(r.trial)
assert len(jitters)==5
e = pd.DataFrame(errors)
e.to_csv(pilot/'known_shifts.csv',index=False)
print('Known shift tests',len(e),'measured',e.px.count(),'median, p95, max',e.px.quantile([.5,.95,1]).round(3).tolist())
assert e.px.count()>=360 and e.px.quantile(.95)<.5
# %% Use the previous sample to set the camera convention. Check the last available frame in the *fixed requested*
# exit+100ms window, never substitute the last passing frame of an interrupted trajectory.
end = f.groupby('trial').tail(1).set_index('trial').join(s[['choice','whole_clip']])
for split in ['prior','test']:
    q = end[end.split.eq(split) & end.x.notna()].copy()
    q['predicted_choice'] = np.where(q.dx_from_reference>0,'right','left')
    print(split,'endpoint direction',sum(q.predicted_choice==q.choice),'of',len(q),pd.crosstab(q.choice,q.predicted_choice).to_dict())
    q[['choice','predicted_choice','dx_from_reference','exit_ms','whole_clip']].to_csv(pilot/f'{split}_direction.csv')

# %% Optional archived overlap, read-only. Overlapping pilot images and two Sol readings are independent of this fit.
archive = os.getenv('MV93_ARCHIVE')
if archive:
    b = Path(archive)
    labels = pd.read_csv(b/'MV93_sol_eval/coordinates.csv').query("stratum!='control'")
    x = f.merge(labels[['trial','frame0','stratum','sol_hp-c_x','sol_hp-c_y']],on=['trial','frame0'],validate='1:1')
    x['error_vs_sol'] = np.hypot(x.x-x['sol_hp-c_x'],x.y-x['sol_hp-c_y'])
    x['raw_error_vs_sol'] = np.hypot(x['dlc_hp-c_x']-x['sol_hp-c_x'],x['dlc_hp-c_y']-x['sol_hp-c_y'])
    x.to_csv(pilot/'sol_comparison.csv',index=False)
    for label,q in x.groupby('stratum'):
        use = q.dropna(subset=['error_vs_sol'])
        print(label,'trials',q.trial.nunique(),'screens',len(use),'of',len(q),'within 20',sum(use.error_vs_sol<=20))
        print(use[['raw_error_vs_sol','error_vs_sol']].quantile([.5,.9]).round(2))
    n = 0
    for r in trials('prior').itertuples():
        with np.load(out/'dlc'/(clip_path(r).stem+'.npz')) as file:
            for prev in [b/'MV93_trajectories',b/'MV93_600ms']:
                h = json.loads((prev/'inputs'/f'{r.trial}.json').read_text())
                lo = max(r.start,h['start']+int(prev.name=='MV93_600ms'))
                hi = min(r.end,h['end'])
                if hi>lo:
                    assert np.array_equal(file['gray_crc32'][lo-r.start:hi-r.start],h['gray_crc32'][lo-h['start']:hi-h['start']])
                    n += hi-lo
    print('Exact image CRC matches',n)
