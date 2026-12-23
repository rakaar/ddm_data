# %% Can a fixed template at onset independently locate the same moving feature in every later image?
# This is a displacement check only. Never recenter on the predicted motion or update the template.
from video import cv2, np,pd,out
from features import offset
from motion import peak
from concurrent.futures import ProcessPoolExecutor
import time

dest = out/'recovery'/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
d = pd.read_csv(dest/'checks.csv').set_index('trial')
anchors = pd.read_csv(dest/'anchor_results.csv').set_index('trial')
model = pd.read_csv(dest/'inference.csv.gz')
groups = {t:g for t,g in model.groupby('trial',sort=False) if d.at[t,'status']!='camera_gap'}
reg = {t:g for t,g in pd.read_csv(dest/'registration_points.csv.gz').groupby('trial',sort=False)}
def test(t):
    g = groups[t]
    raw = np.load(dest/'clips'/f'{t}.npy')
    mid = g[['mean_x','mean_y']].to_numpy()
    start = anchors.loc[t,['start_x','start_y']].to_numpy(float)
    row = dict(trial=t,role=d.at[t,'role'],status='no_start')
    if not np.isfinite(start).all() or g.ab.iloc[0]>10 or g.flip.iloc[0]>10 or g.mass.iloc[0]<.7:
        return row,[]
    if t not in reg or reg[t].relative_difference.max()>4:
        row.update(status='links')
        return row,[]
    q = reg[t]
    displacement = q[['x','y']].to_numpy()
    displacement -= displacement[0].copy()
    path = start+displacement
    contrast = np.linalg.norm(path-mid,axis=1)
    if contrast.max()>20 or g.ab.max()>20:
        row.update(status='location')
        return row,[]
    center = start-offset
    direct = [np.zeros(2)]
    scores = [1.]
    for j in range(1,len(raw)):
        shifts,similarity = [],[]
        for radius in (13,20,28):
            hit = peak(raw[0],raw[j],center,radius)
            if hit is None or hit[1]<.85:
                continue
            rev = peak(raw[j],raw[0],np.rint(center)+hit[0],radius)
            if rev is None or rev[1]<.85 or np.linalg.norm(rev[0]+hit[0])>1.5:
                continue
            shifts.append((hit[0]-rev[0])/2)
            similarity.append(min(hit[1],rev[1]))
        if len(shifts)<2 or np.linalg.norm(np.ptp(shifts,axis=0))>2.5:
            row.update(status='cannot_reidentify',stop=j)
            return row,[]
        direct.append(np.median(shifts,axis=0))
        scores.append(min(similarity))
    err = np.linalg.norm(displacement-direct,axis=1)
    row.update(status='motion_only' if err.max()<=3 else 'disagrees',max_error=err.max(),min_corr=min(scores))
    return row,[(t,frame,*pos,*shift,e,c) for frame,pos,shift,e,c in zip(g.frame0,path,direct,err,scores)]
rows,points = [],[]
with ProcessPoolExecutor(7) as pool:
    for row,track in pool.map(test,groups,chunksize=4):
        rows.append(row)
        points.extend(track)
v = pd.DataFrame(rows)
v.to_csv(dest/'direct_checks.csv',index=False)
pd.DataFrame(points,columns=['trial','frame0','x','y','direct_dx','direct_dy','difference','correlation']).to_csv(dest/'direct_points.csv.gz',index=False)
print(pd.crosstab(v.status,v.role).to_string())
