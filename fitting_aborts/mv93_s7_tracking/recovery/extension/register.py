# %% Two independent displacement measurements per image pair. No resetting the integrated path to detector outputs.
from video import cv2,np,pd,out
from features import offset
from motion import peak
from concurrent.futures import ProcessPoolExecutor
import time,sys
dest = out/'recovery'/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
d = pd.read_csv(dest/'checks.csv').set_index('trial')
f = pd.read_csv(dest/'inference.csv.gz')
groups = {t:g for t,g in f.groupby('trial',sort=False) if d.at[t,'status']!='camera_gap'}
from patch_link import link

def measure(t):
    g = groups[t]
    raw = np.load(dest/'clips'/f'{t}.npy')
    a = g[['A_x','A_y']].to_numpy()
    b = g[['B_x','B_y']].to_numpy()
    est = (a+b)/2
    ab = g.ab.to_numpy()
    trusted = (g.mass.to_numpy()>=.70)&(g.flip.to_numpy()<=10)&(ab<=10)
    r = dict(trial=t,role=d.at[t,'role'],n=len(raw),first_stage=d.at[t,'status'])
    delta,alt,corr,radii = [np.zeros(2)],[np.zeros(2)],[1.],[0]
    for i in range(1,len(raw)):
        result,reason = link(raw[i-1],raw[i],a[i-1]-offset,b[i]-offset)
        if result is None:
            r.update(status=reason,stop=i)
            return r,[]
        dx,back,quality,k = result
        delta.append(dx)
        alt.append(back)
        corr.append(quality)
        radii.append(k)
    x = np.cumsum(delta,axis=0)
    y = np.cumsum(alt,axis=0)
    path = est[0]+x
    reverse = est[-1]+(y-y[-1])
    err = np.linalg.norm(path-est,axis=1)
    disagreement = np.linalg.norm(path-reverse,axis=1)
    drift = np.linalg.norm(x-y,axis=1)
    support = (err<=10)&trusted
    r.update(max_abs=disagreement.max(),max_rel=drift.max(),max_detector=err.max(),fraction=support.mean(),
             start_ok=support[0],end_ok=support[-1],median_detector=np.median(err),min_corr=min(corr))
    if drift.max()>4 or disagreement.max()>10:
        r['status']='drift'
    elif not (support[0] and support[-1] and support.mean()>=.90 and err.max()<=20 and ab.max()<=20):
        r['status']='appearance'
    else:
        r['status']='passed'
    values = [(t,frame,*pos,*back,q,k,de,dd,dl) for frame,pos,back,q,k,de,dd,dl in zip(g.frame0,path,reverse,corr,radii,err,disagreement,drift)]
    return r,values
start = time.monotonic()
rows,tracks = [],[]
with ProcessPoolExecutor(7) as pool:
    for row,path in pool.map(measure,groups,chunksize=4):
        rows.append(row)
        tracks.extend(path)
        if len(rows)%250==0:
            print(len(rows),round(time.monotonic()-start,1),flush=True)
d = pd.DataFrame(rows)
d.to_csv(dest/'registration.csv',index=False)
pd.DataFrame(tracks,columns=['trial','frame0','x','y','reverse_x','reverse_y','corr','radii','model_distance','difference','relative_difference']).to_csv(dest/'registration_points.csv.gz',index=False)
print(pd.crosstab(d.role,d.status).to_string())
print(pd.crosstab(d[d.role=='target'].first_stage,d.status).to_string())
