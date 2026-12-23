# %% Allow in-plane headpiece rotation during local motion estimation.
# The path here starts from the independent onset estimate and uses pixels alone between frames.
from video import cv2, np,pd,out
from features import offset
from concurrent.futures import ProcessPoolExecutor
import time
dest = out/'recovery'/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
d = pd.read_csv(dest/'checks.csv').set_index('trial')
pre = pd.read_csv(dest/'anchor_results.csv').set_index('trial')
f = pd.read_csv(dest/'inference.csv.gz')
groups = {t:g for t,g in f.groupby('trial',sort=False) if d.at[t,'status']!='camera_gap'}
reg = {t:g for t,g in pd.read_csv(dest/'registration_points.csv.gz').groupby('trial',sort=False)}
threshold = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS,25,.0001)
def align(a,b,p,q,rad):
    if min(*p,*q)<rad+1 or max(p[0],q[0])>a.shape[1]-rad-2 or max(p[1],q[1])>a.shape[0]-rad-2:
        return None
    size = 2*rad+1
    x = cv2.getRectSubPix(a,(size,size),tuple(p))
    y = cv2.getRectSubPix(b,(size,size),tuple(q))
    if min(x.std(),y.std())<2:
        return None
    try:
        corr,mat = cv2.findTransformECC(x,y,np.eye(2,3,dtype=np.float32),cv2.MOTION_EUCLIDEAN,threshold,None,3)
    except cv2.error:
        return None
    norm = mat[:,:2]@np.array([rad,rad])+mat[:,2]-rad
    if not (corr>=.88 and abs(mat[0,1])<.4 and np.linalg.norm(norm)<rad*.65):
        return None
    return q-p+norm,corr
def trial_ecc(t):
    g = groups[t]
    row = dict(trial=t,role=d.at[t,'role'],status='no_start')
    start = pre.loc[t,['start_x','start_y']].to_numpy(float)
    if not np.isfinite(start).all() or g.ab.iloc[0]>10 or g.flip.iloc[0]>10 or g.mass.iloc[0]<.7:
        return row,[]
    if t not in reg or reg[t].relative_difference.max()>4:
        row.update(status='links')
        return row,[]
    ref = reg[t][['x','y']].to_numpy()
    ref = ref-ref[0]+start
    mid = g[['mean_x','mean_y']].to_numpy()
    if np.linalg.norm(ref-mid,axis=1).max()>20 or g.ab.max()>20:
        row.update(status='location')
        return row,[]
    raw = np.load(dest/'clips'/f'{t}.npy')
    pos = [start-offset]
    scores = [1.]
    loops = [0.]
    for j in range(1,len(raw)):
        # No model initialization. Start at the preceding location, validating with a different scale in reverse.
        point = pos[-1]
        fwd = align(raw[j-1],raw[j],point,point,14)
        if fwd is None:
            row.update(status='ecc_forward',stop=j)
            return row,[]
        other = point+fwd[0]
        back = align(raw[j],raw[j-1],other,other,17)
        if back is None or np.linalg.norm(back[0]+fwd[0])>1.25:
            row.update(status='ecc_reverse',stop=j)
            return row,[]
        pos.append(point+(fwd[0]-back[0])/2)
        scores.append(min(fwd[1],back[1]))
        err = 0.
        if j>=4 and (j%3==0 or j==len(raw)-1):
            # A larger four-frame alignment can veto accumulated error.
            check = align(raw[j-4],raw[j],pos[j-4],pos[j],16)
            if check is None:
                row.update(status='ecc_long',stop=j)
                return row,[]
            err = np.linalg.norm(pos[j]-pos[j-4]-check[0])
            if err>1.75:
                row.update(status='ecc_long_offset',stop=j)
                return row,[]
        loops.append(err)
    path = np.asarray(pos)+offset
    delta = np.linalg.norm(path-ref,axis=1)
    row.update(status='motion_only' if delta.max()<=3 else 'ecc_disagrees',difference=delta.max(),
               min_corr=min(scores),max_loop=max(loops))
    # Export the measured translation-based motion checked by ECC.
    return row,[(t,frame,*point,*estimate,err,c,lag) for frame,point,estimate,err,c,lag in zip(g.frame0,ref,path,delta,scores,loops)]
rows,points = [],[]
start = time.monotonic()
with ProcessPoolExecutor(7) as pool:
    for row,track in pool.map(trial_ecc,groups,chunksize=4):
        rows.append(row)
        points.extend(track)
        if len(rows)%500==0:
            print(len(rows),round(time.monotonic()-start,1),flush=True)
v = pd.DataFrame(rows)
v.to_csv(dest/'rotation_checks.csv',index=False)
pd.DataFrame(points,columns=['trial','frame0','x','y','ecc_x','ecc_y','difference','correlation','loop']).to_csv(dest/'rotation_points.csv.gz',index=False)
print(pd.crosstab(v.status,v.role).to_string())
