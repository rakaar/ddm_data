# %% Use agreement of the five nearest headpiece templates only where no original/wide seed is available.
from video import pd,out
dest = out/'recovery'
s = pd.read_csv(dest/'screen.csv').set_index('trial')
d = pd.read_csv(dest/'optical_checks.csv').set_index('trial')
p = pd.read_csv(dest/'precheck_checks.csv').set_index('trial')
d = pd.concat([d,p])
b = pd.read_csv(dest/'appearance_checks.csv').set_index('trial')
include = ~s.anchor_ok & ~s.wide_recovered & ~s.index.isin(d[d.seed.isin(['image_pre','wide'])].index)
t = b[b.use & b.index.isin(s.index[include])]
print('template candidates',len(t),'original forward links OK',s.loc[t.index].valid_after.sum())
t[['x','y']].to_csv(dest/'template_seeds.csv')
