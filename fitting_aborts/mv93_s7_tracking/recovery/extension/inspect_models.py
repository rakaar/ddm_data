# %% Agreement against held-out primary tracks. Never fit the models on these clips.
from video import out,pd,np
from pathlib import Path
import sys
dest = out/'recovery'/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
data = pd.read_csv(dest/'locator_A.csv.gz')
if (dest/'locator_B.csv.gz').is_file() and 'A' not in sys.argv:
    data = data.merge(pd.read_csv(dest/'locator_B.csv.gz'),on=['trial','frame0'],validate='1:1')
    data['ab'] = np.hypot(data.A_x-data.B_x,data.A_y-data.B_y)
    for k in ['x','y']:
        data['mean_'+k] = (data['A_'+k]+data['B_'+k])/2
    data['flip'] = data[['A_flip','B_flip']].max(axis=1)
    data['mass'] = data[['A_mass','B_mass']].min(axis=1)
    print(data.groupby(data.trial.map(split.role))[['ab','flip','mass']].quantile([.05,.5,.9,.99]).round(2).to_string())
    data.to_csv(dest/'inference.csv.gz',index=False)
data['role'] = data.trial.map(split.role)
p = pd.read_csv(out/'all/retained_paths.csv.gz')
q = data.merge(p,on=['trial','frame0'],validate='1:1')
assert set(q.trial)==set(split.index[split.role.str.contains('control')])
for m in ['A','B','mean']:
    if m+'_x' in q:
        q[m+'_px'] = np.hypot(q[m+'_x']-q.x,q[m+'_y']-q.y)
        print(m,q.groupby('role')[m+'_px'].quantile([.5,.9,.95,.99,1.]).round(2).unstack().to_string())
        print('within20',q[m+'_px'].le(20).mean())
q.to_csv(dest/'model_controls.csv.gz',index=False)
