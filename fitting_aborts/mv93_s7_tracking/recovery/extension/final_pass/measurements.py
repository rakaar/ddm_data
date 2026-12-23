# %% Saved pixel measurements and association with detector positions. No inferred locations at missing links.
from outer_setup import *
starts = pd.read_csv(dest/'starts.csv').set_index('trial')
kinds=groups
measurements = pd.concat([pd.read_csv(dest/(kind+'_links.csv.gz')) for kind in kinds],ignore_index=True)
links = {t:g for t,g in measurements.groupby('trial',sort=False)}
fittings = outer if outer_only else pd.read_csv(base/'fittings.csv.gz')
fittings = {t:g for t,g in fittings[fittings.trial.isin(s.index)].groupby('trial',sort=False)}
observed = pd.read_csv(base/'movement_paths.csv.gz')
observed = {t:g for t,g in observed[observed.trial.isin(s.index)].groupby('trial',sort=False)}
detail = pd.concat([pd.read_csv(dest/(kind+'_detail.csv.gz')) for kind in kinds],ignore_index=True)
detail = {t:g for t,g in detail.groupby('trial',sort=False)}
reg = pd.read_csv(base/'registration_points.csv.gz')
reg = {t:g for t,g in reg[reg.trial.isin(s.index)].groupby('trial',sort=False)}
def scales(t):
    n=len(network[t])
    pairs=np.full((2,n,3,4),np.nan)
    long=np.full_like(pairs,np.nan)
    for k,src in enumerate([links,detail]):
        if t in src:
            h=src[t]
            val=h[['dx','dy','rx','ry']].to_numpy()
            same=(h.j-h.i).to_numpy()==1
            j,part=h.j.to_numpy(int),h.part.to_numpy(int)
            pairs[k,j[same],part[same]]=val[same]
            long[k,j[~same],part[~same]]=val[~same]
    return pairs,long
