# %% Compare measured motion at the center against measured motion of both outer fittings.
from video import np,pd,out,cv2
from features import offset
from patch_link import link
from concurrent.futures import ProcessPoolExecutor
import time
dest = out/'recovery'/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
d = pd.read_csv(dest/'checks.csv').set_index('trial')
f = pd.read_csv(dest/'geometry.csv.gz').merge(pd.read_csv(dest/'inference.csv.gz'),on=['trial','frame0'],validate='1:1')
pre = pd.read_csv(dest/'anchor_results.csv').set_index('trial')
groups = {t:g for t,g in f.groupby('trial',sort=False) if d.at[t,'status']!='camera_gap'}
reg = {t:g for t,g in pd.read_csv(dest/'registration_points.csv.gz').groupby('trial',sort=False)}
def fit_trial(t):
    g = groups[t]
    raw = np.load(dest/'clips'/f'{t}.npy')
    n = len(g)
    a = g[['left_x','left_y']].to_numpy()
    b = g[['right_x','right_y']].to_numpy()
    geom = g[['cx','cy']].to_numpy()
    center = g[['mean_x','mean_y']].to_numpy()
    row = dict(trial=t,role=d.at[t,'role'],status='fittings_unclear')
    good = g.clear.to_numpy()
    if not (good[0] and good[-1] and good.mean()>=.90 and g.width.between(85,145).all()):
        return row,[]
    start = center[0]
    prev = pre.loc[t,['start_x','start_y']].to_numpy(float)
    if np.isfinite(prev).all():
        start = prev
    row['seed_error'] = np.linalg.norm(start-geom[0])
    if row['seed_error']>15 or g.ab.iloc[0]>10 or g.flip.iloc[0]>10 or g.mass.iloc[0]<.7:
        row.update(status='start_disagreement')
        return row,[]
    # The complex ratio represents the reference point in a coordinate system fixed to the two outer markers.
    left = complex(*a[0])
    right = complex(*b[0])
    uv = (complex(*start)-(left+right)/2)/(left-right)
    motion = []
    min_corr = 1.
    for side in [a,b]:
        first,second = [np.zeros(2)],[np.zeros(2)]
        for i in range(1,n):
            result,reason = link(raw[i-1],raw[i],side[i-1]-offset,side[i]-offset)
            if result is None:
                row.update(status='fitting_'+reason,stop=i)
                return row,[]
            x,y,c,_ = result
            min_corr = min(c,min_corr)
            first.append(x)
            second.append(y)
        one = np.cumsum(first,axis=0)
        two = np.cumsum(second,axis=0)
        dist = np.linalg.norm(side[0]+one-side,axis=1)
        if np.linalg.norm(one-two,axis=1).max()>4 or dist.max()>20 or (dist<=10).mean()<.9:
            row.update(status='fitting_drift')
            return row,[]
        motion.append(one[:,0]+1j*one[:,1])
    u,v = motion
    z = (u+v)/2+uv*(u-v)
    implied = np.column_stack([z.real,z.imag])
    # Never accept a center inferred solely from the fittings.
    if t not in reg:
        row.update(status='no_center_link')
        return row,[]
    q = reg[t]
    displacement = q[['x','y']].to_numpy()
    displacement -= displacement[0].copy()
    predicted = displacement+start
    err = np.linalg.norm(displacement-implied,axis=1)
    geometry_error = np.linalg.norm(predicted-geom,axis=1)
    center_error = np.linalg.norm(predicted-center,axis=1)
    peak = np.maximum(geometry_error,center_error)
    rel = q.relative_difference.max()
    row.update(max_rel=rel,side_vs_center=err.max(),max_geometry=geometry_error.max(),max_net=center_error.max(),
               min_corr=min_corr,median_net=np.median(center_error),median_geom=np.median(geometry_error))
    if rel>4 or err.max()>4 or np.linalg.norm(np.diff(implied,axis=0),axis=1).max()>40:
        row['status']='motion_disagreement'
    elif geometry_error.max()<=20 and (geometry_error<=10).mean()>=.9 and geometry_error[-1]<=10 and geometry_error[0]<=10 and center_error.max()<=20 and g.ab.max()<=20:
        row['status']='passed'
    elif peak.max()<=20 and np.median(geometry_error)<=10 and np.median(center_error)<=10 and g.ab.max()<=20:
        row['status']='motion_only'
    else:
        row['status']='location_disagreement'
    return row,[(t,frame,*pt,*relpos,e) for frame,pt,relpos,e in zip(g.frame0,predicted,implied,err)]
rows,points = [],[]
start = time.monotonic()
with ProcessPoolExecutor(7) as pool:
    for row,path in pool.map(fit_trial,groups,chunksize=4):
        rows.append(row)
        points.extend(path)
        if len(rows)%500==0:
            print(len(rows),round(time.monotonic()-start,1),flush=True)
v = pd.DataFrame(rows)
v.to_csv(dest/'rigid_checks.csv',index=False)
pd.DataFrame(points,columns=['trial','frame0','x','y','side_dx','side_dy','difference']).to_csv(dest/'rigid_points.csv.gz',index=False)
print(pd.crosstab(v.status,v.role).to_string())
