# %% Re-measure every link around the moving feature, independently of DLC jitter.
from video import cv2, np, pd, out, read_clip, trials, clip_path
from motion import patch_motion, LAG
from concurrent.futures import ProcessPoolExecutor
import gzip,json,zlib,time,sys

folder = out/'recovery'
s = pd.read_csv(folder/'screen.csv').set_index('trial')
with gzip.open(out/'camera.jsonl.gz','rt') as f:
    camera = {m['trial']:m for m in map(json.loads,f)}
m = trials('all').set_index('trial',drop=False)
controls = s[s.through_exit].sample(n=120,random_state=930708).index
interest = ~(s.through_exit | s.wide_recovered | s.sol_reference)
run = sys.argv[1] if len(sys.argv)>1 else 'optical'
# A separate precheck also tries image-based pre-sound support for the 305 clean-forward trials.
if run=='optical':
    which = s.index[interest | s.index.isin(controls)]
    seeds = {}
elif run=='precheck':
    which = s.index[s.sol_reference]
    seeds = {}
else:
    seeds = pd.read_csv(folder/(run+'_seeds.csv')).set_index('trial')[['x','y']].T.to_dict('list')
    which = list(seeds)
assert not s.loc[which].index.duplicated().any()
samples = {r.trial:r for r in m.loc[which].itertuples(index=False)}
lk_settings = dict(winSize=(31,31),maxLevel=2,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,25,.01))

def measure(a,b,point):
    fit = patch_motion(a,b,point)
    if fit is None:
        return None,'patch'
    delta,corr = fit
    if np.linalg.norm(delta)>40:
        return None,'step'
    # Check the measured displacement with Lucas-Kanade on a centered ROI in each direction.
    x,y = np.rint(point).astype(int)
    origin = np.maximum([x-90,y-90],0)
    roi = np.s_[origin[1]:y+91,origin[0]:x+91]
    p = (point-origin).astype('float32').reshape(1,1,2)
    q,st,e = cv2.calcOpticalFlowPyrLK(a[roi],b[roi],p,None,**lk_settings)
    if not st.item():
        return None,'lk'
    back,st,e = cv2.calcOpticalFlowPyrLK(b[roi],a[roi],q,None,**lk_settings)
    err = np.linalg.norm((q-p).ravel()-delta)
    rev = np.linalg.norm(back-p)
    if not st.item() or not (rev<=1 and err<=1.5):
        return None,'lk'
    return (delta,corr,err,rev,(q-p).ravel()),'ok'

def measure_trial(trial):
    r = samples[trial]
    row = s.loc[r.trial]
    h = camera[r.trial]
    ms = np.array(h['time_ms'])
    o = int(row.reference_frame0)-r.start
    j = int(row.exit_last_frame0)-r.start
    result = dict(trial=r.trial,control=bool(row.through_exit),status='gap',seed='unavailable')
    gap = (np.diff(h['counter'])!=1)|(np.diff(ms)>13)
    if gap[o:j+1].any() or ms[o]<-13 or not row.exit_covered:
        return result,[]
    raw = read_clip(r)
    with np.load(out/'dlc'/(clip_path(r).stem+'.npz')) as file:
        assert np.array_equal(file['gray_crc32'],[zlib.crc32(x) for x in raw])
        center = file['points'][:,0].astype(float)
    pos = center[:,:2]
    score = center[:,2]
    if r.trial in seeds:
        anchor,kind = np.array(seeds[r.trial]),run
    elif row.anchor_ok:
        anchor,kind = np.array([row.base_x,row.base_y]),'base'
    elif np.isfinite(row.wide_x):
        anchor,kind = np.array([row.wide_x,row.wide_y]),'wide'
    else:
        # Project earlier detections by checked image motion even across a weak detector reading.
        anchor,kind = pos[o].copy(),'provisional'
        estimate = anchor.copy()
        cand = []
        for i in range(o,-1,-1):
            if i<o:
                if gap[i]:
                    break
                values,_ = measure(raw[i+1],raw[i],estimate)
                if values is None:
                    break
                estimate += values[0]
            if score[i]>=.5 and np.linalg.norm(pos[i]-estimate)<=10:
                cand.append(pos[i]+anchor-estimate)
        if len(cand)>=3:
            med = np.median(cand,axis=0)
            close = np.linalg.norm(np.asarray(cand)-med,axis=1)<=6
            if close.sum()>=3:
                anchor,kind = np.median(np.asarray(cand)[close],axis=0),'image_pre'
    result.update(seed=kind,anchor_x=anchor[0],anchor_y=anchor[1])
    path = [anchor]
    lk_pos = anchor.copy()
    checks = [[np.nan,0.,0.,0.,0.]]
    for i in range(o+1,j+1):
        values,status = measure(raw[i-1],raw[i],path[-1])
        if values is None:
            result.update(status=status,first_stop=i+r.start)
            return result,[]
        delta,corr,err,rev,lk_delta = values
        current = path[-1]+delta
        lk_pos = lk_pos+lk_delta
        accum = np.linalg.norm(current-lk_pos)
        lag = np.nan
        if len(path)>=LAG:
            direct = patch_motion(raw[i-LAG],raw[i],path[-LAG])
            if direct is not None:
                lag = np.linalg.norm(direct[0]-(current-path[-LAG]))
        if accum>4 or lag>3:
            result.update(status='drift',first_stop=i+r.start)
            return result,[]
        path.append(current)
        checks.append([corr,err,rev,accum,lag])
    path = np.asarray(path)
    offset = np.linalg.norm(path-pos[o:j+1],axis=1)
    strong = (score[o:j+1]>=.50) & (offset<=10)
    q = np.asarray(checks)
    result.update(status='complete',max_offset=offset.max(),ref_offset=offset[0],
                  end_support=strong[-5:].sum(),end_offset=offset[-1],max_lk=q[:,3].max(),
                  n_strong=strong.sum(),max_lag=np.nanmax(q[:,4]))
    rows = [(r.trial,r.start+o+k,*xy,*q[k],offset[k]) for k,xy in enumerate(path)]
    return result,rows

# %% Retain diagnostics even for provisional paths. Only the later screening creates usable paths.
start = time.monotonic()
summary,frames = [],[]
with ProcessPoolExecutor(6) as pool:
    for res,points in pool.map(measure_trial,samples,chunksize=4):
        summary.append(res)
        frames.extend(points)
        if len(summary)%100==0:
            print(len(summary),round(time.monotonic()-start,1),flush=True)
d = pd.DataFrame(summary)
d.to_csv(folder/(run+'_checks.csv'),index=False)
pd.DataFrame(frames,columns=['trial','frame0','x','y','min_corr','lk_error','lk_return','lk_accum','lag_error','offset']).to_csv(folder/(run+'_points.csv.gz'),index=False)
print(pd.crosstab(d.seed,d.status))
print(d[d.status=='complete'].groupby('seed').agg(n=('trial','size'),supported=('end_support',lambda a:(a>=3).sum()),close=('max_offset',lambda a:(a<=20).sum())))
