# %% Before-sound and end estimates using separate images, with no interpolation or extrapolation across jumps.
from video import cv2, np,pd,out
from features import offset
from motion import peak
from concurrent.futures import ProcessPoolExecutor
import time

dest = out/'recovery'/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
d = pd.read_csv(dest/'checks.csv').set_index('trial')
f = pd.read_csv(dest/'inference.csv.gz')
f['stable'] = (f.mass>=.7)&(f.flip<=10)&(f.ab<=10)
current = {t:g for t,g in f.groupby('trial',sort=False) if d.at[t,'status']!='camera_gap'}
pre = {t:g for t,g in pd.read_csv(dest/'pre_inference.csv.gz').groupby('trial')}
registration = pd.read_csv(dest/'registration_points.csv.gz')
paths = {t:g for t,g in registration.groupby('trial',sort=False)}
def direct(a,b,point,radii=(14,22)):
    # Estimate the position in b from a without summing intervening optical flow.
    votes = []
    for radius in radii:
        match = peak(a,b,point,radius)
        if match is None:
            continue
        back = peak(b,a,np.rint(point)+match[0],radius)
        if back is None or np.linalg.norm(match[0]+back[0])>1.5:
            continue
        votes.append((match[0]-back[0])/2)
    if not votes or np.linalg.norm(votes[0]-votes[-1])>2:
        return None
    return np.mean(votes,axis=0)

def consensus(images,xy,stable,end):
    votes = []
    for frame,point,ok in zip(images,xy,stable):
        if not ok:
            continue
        delta = direct(frame,end,point-offset)
        if delta is not None:
            votes.append(point+delta)
    if len(votes)<3:
        return None
    votes = np.array(votes)
    med = np.median(votes,axis=0)
    tight = np.linalg.norm(votes-med,axis=1)<=5.
    if tight.sum()<3 or tight.mean()<.65:
        return None
    return np.median(votes[tight],axis=0)
def measure(t):
    g = current[t]
    raw = np.load(dest/'clips'/f'{t}.npy')
    previous = np.load(dest/'pre'/f'{t}.npy')
    prior = pre[t]
    mid = g[['mean_x','mean_y']].to_numpy()
    start = consensus(previous[-8:],prior[['x','y']].to_numpy()[-8:],prior.stable.values[-8:],raw[0])
    stop = consensus(raw[-7:-1],mid[-7:-1],g.stable.values[-7:-1],raw[-1])
    row = dict(trial=t,role=d.at[t,'role'],status='no_start')
    if start is None or np.linalg.norm(start-mid[0])>10:
        return row,[]
    row.update(start_x=start[0],start_y=start[1],status='no_end')
    if stop is not None:
        row.update(stop_x=stop[0],stop_y=stop[1])
    if t not in paths:
        row.update(status='pair_failed')
        return row,[]
    p = paths[t]
    forward = p[['x','y']].to_numpy()
    backward = p[['reverse_x','reverse_y']].to_numpy()
    path = start+forward-forward[0]
    err = np.linalg.norm(path-mid,axis=1)
    reliable = g.stable.values
    support = (err<=10)&reliable
    # Extra countercheck with direct overlapping links, including an independently located final frame.
    comparisons = []
    for i in range(0,len(path)-1,3):
        j = min(i+5,len(path)-1)
        if j==i:
            continue
        step = direct(raw[i],raw[j],path[i]-offset,(11,18,24))
        if step is not None:
            comparisons.append(np.linalg.norm(step-(path[j]-path[i])))
    checked = len(comparisons)
    tested = len(range(0,len(path)-1,3))
    max_lag = max(comparisons,default=np.inf)
    drift = np.linalg.norm((forward-forward[0])-(backward-backward[0]),axis=1)
    row.update(max_rel=drift.max(),max_lag=max_lag,lag_fraction=checked/tested,detector_max=max(err),
               detector_median=np.median(err),detector_good=reliable.mean(),support_fraction=support.mean())
    if stop is not None:
        reverse = stop+backward-backward[-1]
        discrepancy = np.linalg.norm(path-reverse,axis=1).max()
        row['max_abs'] = discrepancy
    else:
        discrepancy = np.inf
    if max_lag>3 or checked/tested<.75 or drift.max()>4:
        row['status']='motion'
    elif discrepancy<=10 and err.max()<=20 and support.mean()>=.90 and g.ab.max()<=20 and np.linalg.norm(stop-mid[-1])<=10:
        row['status']='passed'
    elif (err.max()<=20 and np.median(err)<=10 and reliable.mean()>=.90 and g.ab.max()<=20 and
          max_lag<=2.5 and checked==tested and drift.max()<=3):
        row['status']='motion_only'
    else:
        row['status']='unconfirmed'
    return row,[(t,frame,*point,dist) for frame,point,dist in zip(g.frame0,path,err)]
rows,points = [],[]
start = time.monotonic()
with ProcessPoolExecutor(7) as pool:
    for row,track in pool.map(measure,current,chunksize=4):
        rows.append(row)
        points.extend(track)
        if len(rows)%500==0:
            print(len(rows),round(time.monotonic()-start,1),flush=True)
v = pd.DataFrame(rows)
v.to_csv(dest/'anchor_results.csv',index=False)
pd.DataFrame(points,columns=['trial','frame0','x','y','model_distance']).to_csv(dest/'anchor_measured.csv.gz',index=False)
print(pd.crosstab(v.role,v.status).to_string())
