# %% Track the same textured neighborhoods over time. Do not refresh points from detectors.
from cohort import *
from concurrent.futures import ProcessPoolExecutor
import time
starts = pd.read_csv(dest/'starts.csv').set_index('trial')
xx,yy = np.meshgrid(np.arange(-18,19,dtype='float32'),np.arange(-18,19,dtype='float32'))
def follow(raw,anchor,win,stride=1):
    center = (anchor-offset).astype('float32')
    grid = np.mgrid[-22:23:4,-22:23:4].reshape(2,-1).T.astype('float32')
    if win==25:
        grid += 2
    pts = grid[distance(grid)<=22]
    p = (pts+center).reshape(-1,1,2)
    result = np.full((len(raw),9),np.nan)
    result[0] = [*anchor,len(p),1,0,1,1,10,0]
    params = dict(winSize=(win,win),maxLevel=2,criteria=(3,25,.01))
    # With stride two the two interleaved chains separately start at the reference.
    for first in range(1,stride+1):
        prev = 0
        start = pts.copy()
        q = p.copy()
        for k in range(first,len(raw),stride):
            b,st,_ = cv2.calcOpticalFlowPyrLK(raw[prev],raw[k],q,None,**params)
            rev,rb,_ = cv2.calcOpticalFlowPyrLK(raw[k],raw[prev],b,None,**params)
            ok = (st.ravel()>0)&(rb.ravel()>0)&(distance((rev-q)[:,0])<=.8)
            ok &= (b[:,0]>=6).all(axis=1)&(b[:,0]<[raw.shape[2]-6,raw.shape[1]-6]).all(axis=1)
            if ok.sum()<8: break
            q,start = b[ok],start[ok]
            mat,mask = cv2.estimateAffinePartial2D(start,q[:,0],method=cv2.RANSAC,ransacReprojThreshold=1.75,maxIters=100,confidence=.995,refineIters=8)
            if mat is None: break
            hit = mask.ravel()>0
            if hit.sum()<6: break
            transform,point = mat[:,:2],mat[:,2]
            spread = np.linalg.svd(start[hit]-start[hit].mean(0),compute_uv=False)[1]/np.sqrt(hit.sum())
            # Compare this pose with the immediately preceding pose of this chain in original pixels.
            scale = distance(transform[:,0])
            angle = np.arctan2(mat[1,0],mat[0,0])
            warp = cv2.remap(raw[k],(point[0]+mat[0,0]*xx+mat[0,1]*yy).astype('float32'),
                 (point[1]+mat[1,0]*xx+mat[1,1]*yy).astype('float32'),cv2.INTER_LINEAR)
            if prev==0:
                before = cv2.getRectSubPix(raw[0],(37,37),tuple(center))
            corr = cv2.matchTemplate(warp,before,cv2.TM_CCOEFF_NORMED).item() if min(warp.std(),before.std())>=2 else 0
            result[k] = [*(point+offset),hit.sum(),hit.mean(),distance(start[hit].mean(0)),scale,corr,spread,angle]
            prev,before = k,warp
    return result

def measure(t):
    g = network[t]
    raw = images(t)
    h = starts.loc[t]
    i,j,gaps = interval(t)
    segments = np.split(np.arange(j-i+1),gaps[gaps<j-i]+1)
    results = []
    m = g[['mean_x','mean_y']].to_numpy()
    geo = g[['cx','cy']].to_numpy()
    for idx in segments:
        a,b = idx[0],idx[-1]
        seed = h.seed if a==0 else 'restart'
        anchor = np.array([h.x,h.y]) if a==0 else m[a]
        if not np.isfinite(anchor).all() or a:
            # Fittings supply a separate *location* estimate when the detector is ambiguous.
            if g.clear.iloc[a] and distance(geo[a]-m[a])<=20:
                anchor = geo[a]
                seed = 'geometry'
            else:
                anchor = m[a]
                seed = 'single'
        sub = raw[a:b+1]
        boosted = cv2.LUT(sub.reshape(-1,raw.shape[-1]),np.minimum(255,np.arange(256)*3).astype('uint8')).reshape(sub.shape)
        forward = follow(sub,anchor,17)
        stagger = follow(boosted,anchor,25,2)
        stop = m[b]
        if not g.stable.iloc[b] and g.clear.iloc[b]:
            stop = geo[b]
        backward = follow(boosted[::-1],stop,25)[::-1]
        results.append(pd.DataFrame(np.column_stack([forward,stagger,backward]),columns=[
            prefix+'_'+c for prefix in ('f','s','b') for c in ('x','y','n','share','bias','scale','corr','spread','angle')
        ]).assign(trial=t,k=idx,segment=a,seed=seed))
    return pd.concat(results,ignore_index=True)
# %%
then = time.monotonic()
with ProcessPoolExecutor(8) as pool:
    for group in ('target','control','stress'):
        table = pd.concat(pool.map(measure,s.index[s.group==group],chunksize=3),ignore_index=True)
        table.to_csv(dest/(group+'_material.csv.gz'),index=False,float_format='%.6f',compression={'method':'gzip','compresslevel':2})
        print(group,round(time.monotonic()-then,1),len(table),flush=True)
