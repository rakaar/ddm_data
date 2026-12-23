# %% Extend the same per-marker checks to other trials. The 1,085 already measured are reused.
import os
from cohort import *
outer_only=os.environ.get('MV93_OUTER_ONLY')=='1'
if outer_only:
    s=pd.read_csv(base/'trial_index.csv').set_index('trial')
    s=s[~s.index.isin(network)].copy()
    s['group']='additional'
    assert len(s)==7339 and not s.camera_exclusion.any()
    outer=pd.read_csv(dest/'outer_predictions.csv.gz')
    outer=outer[outer.trial.isin(s.index)].copy()
    outer['mean_x']=outer['left_x']
    outer['mean_y']=outer['left_y']
    network={t:g for t,g in outer.groupby('trial',sort=False)}
    def interval(t):
        return 0,len(network[t])-1,np.empty(0,dtype=int)
    def images(t):
        d=dest/'full' if s.at[t,'role'] in ['fit_A','fit_B','first_pass'] else base/'clips'
        a=np.load(d/f'{t}.npy',mmap_mode='r')
        assert len(a)==len(network[t])
        return a
groups=['additional'] if outer_only else ['target','control','stress']
parts=[1,2] if outer_only else [0,1,2]
