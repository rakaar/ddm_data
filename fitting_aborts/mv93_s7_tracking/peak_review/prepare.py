# %% Sample whole trials, then make lossless display copies from the verified camera data.
from video import np, pd, out, read_clip, trials, clip_path
from concurrent.futures import ProcessPoolExecutor
import gzip, json, zlib, hashlib

seed = 20261222
rng = np.random.default_rng(seed)
site = out/'peak_review'
public = site/'public'
(public/'clips').mkdir(exist_ok=True,parents=True)
base = out/'recovery/extension'
final = base/'final_pass'
d = pd.read_csv(final/'trial_index.csv').set_index('trial').sort_index()
audit = pd.read_csv(site/'reports/trial_quality.csv').set_index('trial')
bands = ['0–200','>200–350']
rows=[]
for band in bands:
    eligible = d[d.has_motion & d.rt_band.eq(band)]
    chosen = rng.choice(eligible.index.to_numpy(), size=100, replace=False)
    extras = eligible.index[eligible.audit_flag & ~eligible.index.isin(chosen)]
    for tag,group in [('random',chosen),('flagged_extra',extras)]:
        for i,t in enumerate(group):
            rows.append(dict(trial=int(t),sample=tag,band=band,order=i+1,pool=len(eligible)))
sample = pd.DataFrame(rows).set_index('trial')
assert sample.index.is_unique and len(sample[sample['sample']=='random'])==200
assert sample[sample['sample']=='random'].pool.unique().tolist()==[4651,2371]
sample.join(d[['session','rt_ms','choice','success','tier','method','audit_flag','has_center','reference_frame0',
               'exit_last_frame0','filename','camera_csv']]).join(audit[['raw_clean','raw_jitter','final_jitter']]).to_csv(site/'reports/sample.csv')

# %% Only measured coordinates are overlaid, including display-only positions for movement-only trials.
fields=['trial','frame0','x','y']
centers=pd.read_csv(final/'center_paths.csv.gz',usecols=fields)
xy=pd.concat([pd.read_csv(x/'review_coordinates.csv.gz',usecols=fields) for x in [base,final]])
xy=xy[xy.trial.map(d.tier)=='motion_only']
xy=pd.concat([centers,xy])
movement=pd.read_csv(final/'movement_paths.csv.gz',usecols=['trial','frame0','dx_from_reference','dy_from_reference'])
assert len(xy)==len(movement)==225207
tracked=movement.merge(xy,on=['trial','frame0'],validate='1:1')
assert len(tracked)==len(movement)
for axis in ('x','y'):
    assert np.allclose(tracked[axis]-tracked.groupby('trial')[axis].transform('first'),tracked['d'+axis+'_from_reference'],rtol=0,atol=.00001)
cols=['trial','frame0','sound_ms','counter','dlc_hp-c_x','dlc_hp-c_y','dlc_hp-c_score']
f=pd.read_csv(out/'all/frames.csv.gz',usecols=cols)
f=f[f.trial.isin(sample.index)].merge(tracked,on=['trial','frame0'],how='left',validate='1:1')
for side in ('left','right'):
    p=pd.read_csv(final/f'{side}_fitting_paths.csv.gz',usecols=fields)
    f=f.merge(p.rename(columns={'x':side+'x','y':side+'y'}),on=['trial','frame0'],how='left',validate='1:1')
f=f.sort_values(['trial','frame0'])
by_trial={t:g.reset_index(drop=True) for t,g in f.groupby('trial')}
clips={v.trial:v for v in trials('all').itertuples() if v.trial in sample.index}

# %% Store the first grayscale frame and subsequent unsigned byte differences. Gzip is decoded by the browser.
def prepare(t):
    rec=clips[t]
    row=d.loc[t]
    q=audit.loc[t]
    g=by_trial[t].copy()
    a=read_clip(rec)
    assert a.shape==(len(g),500,700)
    assert np.array_equal(g.frame0,np.arange(rec.start,rec.end))
    expected=np.load(out/'dlc'/(clip_path(rec).stem+'.npz'))['gray_crc32']
    assert np.array_equal([zlib.crc32(x) for x in a],expected)
    idx=g.frame0.between(row.reference_frame0,row.exit_last_frame0)
    assert idx.equals(g.x.notna()) and np.all(np.diff(g.counter[idx])==1)
    assert idx.sum()>1 and g.sound_ms.is_monotonic_increasing
    assert g.loc[g.sound_ms<=0,'frame0'].iloc[-1]==row.reference_frame0
    assert g.loc[g.sound_ms<=row.rt_ms,'frame0'].iloc[-1]==row.exit_last_frame0
    lo,hi=np.percentile(a[::4,::2,::2],[1,99.5])
    delta=a.copy()
    delta[1:]=a[1:]-a[:-1]
    packet=gzip.compress(delta.tobytes(),compresslevel=2,mtime=0)
    path=public/'clips'/f'{t}.gray'
    path.with_suffix('.tmp').write_bytes(packet)
    path.with_suffix('.tmp').replace(path)
    restored=np.frombuffer(gzip.decompress(path.read_bytes()),np.uint8).reshape(a.shape)
    assert np.array_equal(np.cumsum(restored,axis=0,dtype=np.uint8),a)
    info=sample.loc[t]
    frames=g[['sound_ms','frame0','x','y','dx_from_reference','dy_from_reference','dlc_hp-c_x','dlc_hp-c_y','dlc_hp-c_score',
              'leftx','lefty','rightx','righty']]
    return dict(id=int(t),band=bands.index(info.band),extra=info['sample']!='random',order=int(info.order),
        session=int(row.session),date=row.date,rt=float(row.rt_ms),choice=row.choice,success=int(row.success),method=row.method,
        center=bool(row.has_center),flag=bool(row.audit_flag),rawPass=bool(q.raw_clean),low=float(q.raw_low06),
        rawJitter=None if pd.isna(q.raw_jitter) else float(q.raw_jitter),jitter=None if pd.isna(q.final_jitter) else float(q.final_jitter),
        lo=int(lo),hi=int(hi),start=int(row.reference_frame0-rec.start),end=int(row.exit_last_frame0-rec.start),
        frames=json.loads(frames.to_json(orient='values',double_precision=6)),
        digest=hashlib.sha256(a.tobytes()).hexdigest(),bytes=len(packet))

with ProcessPoolExecutor(6) as pool:
    records=list(pool.map(prepare,sample.index,chunksize=2))
distribution,edges=np.histogram(d.loc[d.has_motion,'rt_ms'],bins=np.arange(0,601,10))
summary=pd.read_csv(site/'reports/quality_summary.csv')
catalog=dict(seed=seed,trials=records,histogram=distribution.tolist(),summary=summary.to_dict('records'))
(public/'catalog.tmp').write_text(json.dumps(catalog,allow_nan=False,separators=(',',':')))
(public/'catalog.tmp').replace(public/'catalog.json')
print(len(records),'clips,',sum(len(r['frames']) for r in records),'frames,',sum(r['bytes'] for r in records),'bytes')
print(sample.join(d[['session','has_center']]).join(audit.raw_clean).groupby(['band','sample']).agg({'session':'nunique','has_center':'sum','raw_clean':'sum'}))
