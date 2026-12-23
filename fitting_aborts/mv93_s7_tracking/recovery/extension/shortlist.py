# %% Test independent reverse tracks from the exit appearance estimate against the untouched candidate.
from video import np,pd,out
from features import follow
from concurrent.futures import ProcessPoolExecutor
base = out/'recovery'
dest = base/'extension'
s = pd.read_csv(dest/'split.csv').set_index('trial')
a = pd.read_csv(base/'exit_appearance.csv').set_index('trial')
old = pd.read_csv(base/'review_only_paths.csv.gz')
tracks = {t:g[['x','y']].to_numpy() for t,g in old.groupby('trial')}
def compare(t):
    raw = np.load(dest/'clips'/f'{t}.npy')
    p = tracks[t]
    assert len(raw)==len(p)
    reverse,q = follow(raw[::-1],a.loc[t,['x','y']].to_numpy(float))
    diff = np.linalg.norm(reverse-p[::-1][:len(reverse)],axis=1)
    drift = np.linalg.norm((reverse-reverse[0])-(p[::-1][:len(reverse)]-p[-1]),axis=1)
    return dict(trial=t,n=len(p),reached=len(reverse),max_difference=diff.max(),max_relative_difference=drift.max(),
                min_corr=q[:,0].min(),backcheck=len(reverse)==len(p) and diff.max()<=8 and drift.max()<=4)
with ProcessPoolExecutor(5) as pool:
    d = pd.DataFrame(list(pool.map(compare,s[s.shortlist].index)))
d.to_csv(dest/'shortlist_checks.csv',index=False)
print(d.describe().round(3).to_string())
print(d.backcheck.value_counts())
