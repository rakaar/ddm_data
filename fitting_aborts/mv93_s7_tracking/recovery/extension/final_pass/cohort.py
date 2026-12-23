# %% Frozen cohort and timing. All input estimates were made before this pass.
from video import cv2, np, pd, out
import gzip,json
from features import offset

base = out/'recovery'/'extension'
dest = base/'final_pass'
s = pd.read_csv(base/'trial_index.csv').set_index('trial')
s = s[(s.tier=='unresolved')|s.role.str.contains('control')|(s.tier=='motion_only')].copy()
s['group'] = np.select([s.tier=='unresolved',s.tier=='motion_only'],['target','stress'],default='control')
assert s.group.value_counts().to_dict()=={'control':662,'target':275,'stress':148}
meta = pd.read_csv(base/'anchor_results.csv').set_index('trial')
pred = pd.read_csv(base/'inference.csv.gz')
pred = pred[pred.trial.isin(s.index)].merge(pd.read_csv(base/'geometry.csv.gz',usecols=['trial','frame0','cx','cy','clear','left_x','left_y','right_x','right_y']),on=['trial','frame0'],validate='1:1')
pred['stable'] = (pred.ab<=10)&(pred.flip<=10)&(pred.mass>=.7)
network = {t:g.reset_index(drop=True) for t,g in pred.groupby('trial',sort=False)}
pre = pd.read_csv(base/'pre_inference.csv.gz')
previous = {t:g for t,g in pre[pre.trial.isin(s.index)].groupby('trial',sort=False)}
with gzip.open(out/'camera.jsonl.gz','rt') as f:
    camera = {m['trial']:m for m in map(json.loads,f) if m['trial'] in s.index}
def interval(t):
    # No link may cross a lost counter or a long interval. Endpoints also require coverage to exit.
    h = camera[t]
    i = int(s.at[t,'reference_frame0'])-h['start']
    j = int(s.at[t,'exit_last_frame0'])-h['start']
    ms = np.array(h['time_ms'])
    gap = (np.diff(h['counter'])!=1)|(np.diff(ms)>13)
    assert ms[i]<=0<ms[i+1] and ms[j]<=s.at[t,'rt_ms']<ms[j+1]
    inds = np.flatnonzero(gap[i:j+1])
    return i,j,inds
def images(t):
    return np.load(base/'clips'/f'{t}.npy',mmap_mode='r')
def distance(points):
    return np.linalg.norm(points,axis=-1)
