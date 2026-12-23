# %% Freeze disjoint training and comparison sets. Inputs are grayscale pixels only.
from video import cv2, np, pd, out, trials, clip_path
from concurrent.futures import ProcessPoolExecutor
import zlib, time

base = out/'recovery'
dest = base/'extension'
cache = dest/'clips'
cache.mkdir(exist_ok=True)
s = pd.read_csv(base/'screen.csv').set_index('trial')
s['old_tier'] = pd.read_csv(base/'coverage_index.csv').set_index('trial').tier
s['shortlist'] = s.index.isin(pd.read_csv(base/'review_shortlist.csv').trial)
short = s[s.shortlist]
assert len(short)==108 and short.old_tier.eq('review_only').all()
s['role'] = 'target'
s.loc[s.old_tier=='recovered','role'] = 'first_pass'
# Keep two whole sessions and another 240 randomly sampled trials for external agreement checks.
s.loc[s.through_exit & s.session.isin([31,43]),'role'] = 'session_control'
train = s[s.through_exit & ~s.session.isin([31,43])].sample(frac=1,random_state=930220)
s.loc[train.index[:240],'role'] = 'trial_control'
s.loc[train.index[240::2],'role'] = 'fit_A'
s.loc[train.index[241::2],'role'] = 'fit_B'
assert s.role.eq('target').sum()==1688
s[['session','role','shortlist','old_tier','reference_frame0','exit_last_frame0']].to_csv(dest/'split.csv')
print(s.role.value_counts(),flush=True)
rows = {r.trial:r for r in trials('all').itertuples()}
def save(t):
    path = cache/f'{t}.npy'
    if path.exists():
        return
    r = rows[t]
    i = int(s.at[t,'reference_frame0'])-r.start
    j = int(s.at[t,'exit_last_frame0'])-r.start
    ids = np.arange(i,j+1)
    if s.at[t,'role'].startswith('fit'):
        ids = np.unique(np.linspace(i,j,7).round().astype(int))
    cap = cv2.VideoCapture(str(clip_path(r)),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    crc = np.load(out/'dlc'/(clip_path(r).stem+'.npz'))['gray_crc32']
    a = np.empty((len(ids),256,448),dtype=np.uint8)
    k = 0
    for m in range(j+1):
        assert cap.grab()
        if m==ids[k]:
            ok,bgr = cap.retrieve()
            assert ok
            gray = bgr[:,:,0].copy()
            assert zlib.crc32(gray)==crc[m]
            a[k] = gray[244:,152:600]
            k += 1
    cap.release()
    assert k==len(a)
    with path.with_suffix('.tmp').open('wb') as f:
        np.save(f,a)
    path.with_suffix('.tmp').replace(path)
start = time.monotonic()
order = list(short.index) + s.index[~s.shortlist & (s.role=='trial_control')].tolist()
early = set(order)
order += [t for t in s.index if t not in early and s.at[t,'role']!='first_pass']
assert len(order)==len(set(order))==len(s)-617
with ProcessPoolExecutor(8) as pool:
    for k,_ in enumerate(pool.map(save,order,chunksize=4),1):
        if k%250==0:
            print(k,round(time.monotonic()-start,1),flush=True)
print('complete',len(order))
