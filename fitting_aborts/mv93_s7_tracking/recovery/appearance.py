# %% Retrieve pre-sound headpiece templates from other accepted trials of the same session.
# These are agreement checks against primary anchors, never anatomical ground truth.
from video import np,pd,out,cv2,clip_path,trials
from concurrent.futures import ProcessPoolExecutor
import zlib, time, sys
endpoint = sys.argv[1:] == ['exit']
folder = out/'recovery'
s = pd.read_csv(folder/'screen.csv').set_index('trial')
d = pd.read_csv(folder/'optical_checks.csv').set_index('trial')
holdout = d[d.control].index
assert len(holdout)==120
s['template'] = s.through_exit & ~s.index.isin(holdout)
event = 'exit_last_frame0' if endpoint else 'reference_frame0'
f = pd.read_csv(out/'all/frames.csv.gz',usecols=['trial','frame0','x','y','dlc_hp-c_x','dlc_hp-c_y','dlc_hp-c_score'])
f = f[f.frame0==f.trial.map(s[event])].set_index('trial')
s['cx'] = f['dlc_hp-c_x']
s['cy'] = f['dlc_hp-c_y']
exclude = {}
if endpoint:
    # Validate only, with no overlapping source trials between the start and end template sets.
    source = pd.read_csv(folder/'similar_trials.csv')
    exclude = source.groupby('trial').source_trial.agg(set).to_dict()
    s['base_x'],s['base_y'] = f.x,f.y
    s['template'] &= (f['dlc_hp-c_score']>=.50) & (np.hypot(f.x-s.cx,f.y-s.cy)<=10)
    q = pd.read_csv(folder/'trial_decisions.csv').set_index('trial')
    s = s[s.template | s.index.isin(holdout) | s.index.isin(q[q.tier!='unresolved'].index)].copy()
rows = {r.trial:r for r in trials('all').itertuples()}
cache = folder/('exit_crops' if endpoint else 'reference_crops')
cache.mkdir(exist_ok=True)
def images(t):
    target = cache/(str(t)+'.npy')
    if target.exists():
        return
    r = rows[t]
    cap = cv2.VideoCapture(str(clip_path(r)),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    i = int(s.at[t,event])-r.start
    for _ in range(i):
        assert cap.grab()
    ok,frame = cap.read()
    cap.release()
    gray = frame[:,:,0].copy()
    assert ok and zlib.crc32(gray)==np.load(out/'dlc'/(clip_path(r).stem+'.npz'))['gray_crc32'][i]
    np.save(target,gray[285:,140:605])
def match_session(session):
    subset = s[s.session==session]
    bank = []
    for t,r in subset[subset.template].iterrows():
        img = np.load(cache/(str(t)+'.npy'))
        center = np.array([r.base_x-140,r.base_y-285])
        x,y = np.rint(center).astype(int)
        if not (32<=x<img.shape[1]-32 and 24<=y<img.shape[0]-19):
            continue
        # Bias the field toward the headpiece above the center, avoiding black image borders.
        template = img[y-24:y+19,x-32:x+33].copy()
        bank.append((t,template,center-[x,y]))
    results = []
    for t,r in subset[~subset.template].iterrows():
        img = np.load(cache/(str(t)+'.npy'))
        x,y = np.rint([r.cx-140,r.cy-285]).astype(int)
        l,u = max(0,x-54),max(0,y-46)
        roi = img[u:y+41,l:x+55]
        if min(roi.shape)<43 or roi.shape[1]<65:
            continue
        nearest = []
        for source,patch,frac in bank:
            if source in exclude.get(t,()):
                continue
            sim = cv2.matchTemplate(roi,patch,cv2.TM_CCOEFF_NORMED)
            _,peak,_,(a,b) = cv2.minMaxLoc(sim)
            if min(a,b,sim.shape[1]-a-1,sim.shape[0]-b-1)==0:
                continue
            center = np.array([l+a+32+140,u+b+24+285])+frac
            nearest.append((peak,source,*center))
        nearest.sort(reverse=True)
        for rank,hit in enumerate(nearest[:5],1):
            results.append((t,rank,*hit))
    return results

# %% Pre-specify the same search and checks for held-out controls and rejected trials.
start = time.monotonic()
with ProcessPoolExecutor(6) as pool:
    for k,_ in enumerate(pool.map(images,s.index,chunksize=12),1):
        if k%1000==0:
            print('crops',k,round(time.monotonic()-start,1),flush=True)
    records = []
    for batch in pool.map(match_session,s.session.unique()):
        records.extend(batch)
hits = pd.DataFrame(records,columns=['trial','rank','correlation','source_trial','x','y'])
assert s.loc[hits.source_trial].template.all() and hits.trial.ne(hits.source_trial).all()
assert np.array_equal(s.loc[hits.trial].session.to_numpy(),s.loc[hits.source_trial].session.to_numpy())
hits.to_csv(folder/('exit_examples.csv' if endpoint else 'similar_trials.csv'),index=False)
g = hits.groupby('trial')
summary = g.agg(x=('x','median'),y=('y','median'),n=('rank','size'),corr=('correlation','min'))
summary['max_distance'] = np.hypot(hits.x-hits.trial.map(summary.x),hits.y-hits.trial.map(summary.y)).groupby(hits.trial).max()
summary['offset'] = np.hypot(summary.x-s.cx,summary.y-s.cy)
summary['use'] = (summary.n==5) & (summary['corr']>=.80) & (summary.max_distance<=6) & (summary.offset<=10)
summary['control'] = summary.index.isin(holdout)
summary['control_diff'] = np.hypot(summary.x-s.base_x,summary.y-s.base_y).where(summary.control)
if endpoint:
    paths = pd.concat([pd.read_csv(folder/(k+'_paths.csv.gz')) for k in ('recovered','review_only')])
    ends = paths[paths.frame0==paths.trial.map(s.exit_last_frame0)].set_index('trial')
    summary['tier'] = q.tier
    summary['distance_to_path'] = np.hypot(summary.x-ends.x,summary.y-ends.y)
    summary['last_score'] = f['dlc_hp-c_score']
    summary['extra_support'] = summary.use & (summary.distance_to_path<=6) & (summary.last_score>=.35)
    print(pd.crosstab(summary.tier,summary.extra_support))
summary.to_csv(folder/('exit_appearance.csv' if endpoint else 'appearance_checks.csv'))
print(pd.crosstab(summary.control,summary.use))
print(summary[summary.control & summary.use].control_diff.describe())
