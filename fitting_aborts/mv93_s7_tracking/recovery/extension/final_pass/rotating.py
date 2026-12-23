# %% Rotation-aware registration of the isolated markers, with bidirectional and longer-baseline checks.
from outer_setup import *
from concurrent.futures import ProcessPoolExecutor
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
prefix='additional_' if outer_only else ''
scores=pd.read_csv(dest/(prefix+'segments.csv'))
existing=set(map(tuple,scores[scores.complete][['trial','part']].values))
det=outer if outer_only else pd.read_csv(base/'fittings.csv.gz')
fits={t:g for t,g in det[det.trial.isin(s.index)].groupby('trial',sort=False)}
def measure(t):
    if all((t,k) in existing for k in parts):return [],[]
    g=network[t]
    n=len(g)
    _,_,gap=interval(t)
    if len(gap) or n<3:return [],[]
    raw=images(t)
    records,points=[],[]
    for k in parts:
        if (t,k) in existing:continue
        if k:
            name=['','left','right'][k]
            f=fits[t]
            ok=((f[name+'_mass']>=.7)&(f[name+'_flip']<=10)).to_numpy()
        else:
            name='mean'
            ok=g.stable.to_numpy()
        p=g[[name+'_x',name+'_y']].to_numpy()-offset
        r=dict(trial=t,part=k,group=s.at[t,'group'],status='detector')
        records.append(r)
        if not (ok[0] and ok[-1] and ok.mean()>=.90):continue
        # The other fitting can be hidden. Test identity using this marker's reflected prediction and actual raw texture.
        r['status']='registration'
        one=[np.zeros(2)]
        two=[np.zeros(2)]
        quality=[1.]
        for i in range(1,n):
            x=align(raw[i-1],raw[i],p[i-1],p[i],12)
            y=align(raw[i],raw[i-1],p[i],p[i-1],16)
            if x is None or y is None or distance(x[0]+y[0])>1.25 or distance(x[0])>40: break
            one.append(x[0])
            two.append(-y[0])
            quality.append(min(x[1],y[1]))
        r['links']=len(one)-1
        if len(one)!=n:continue
        a=np.cumsum(one,0)
        b=np.cumsum(two,0)
        loc=p[0]+a
        peak=distance(loc-p)
        r.update(status='disagreement',drift=distance(a-b).max(),max_detector=peak.max(),
                 support=(ok&(peak<=10)).mean(),min_corr=min(quality))
        if r['drift']>4 or peak[-1]>10 or peak.max()>20 or r['support']<.90:continue
        # Shorter third-baseline check with a fresh template on each actual frame, at the integrated location.
        lag=[]
        for i in range(2,n):
            x=align(raw[i-2],raw[i],loc[i-2],loc[i],14)
            if x is not None:lag.append(distance(x[0]-(a[i]-a[i-2])))
        r.update(status='indirect',lag_fraction=len(lag)/(n-2),max_lag=max(lag,default=np.inf))
        if r['lag_fraction']<.80 or r['max_lag']>2.5:continue
        r['status']='passed'
        points.extend((t,i,k,0,*pt,*u) for i,(pt,u) in enumerate(zip(loc+offset,a)))
    return records,points
rows,points=[],[]
with ProcessPoolExecutor(8) as pool:
    for entries,paths in pool.map(measure,s.index,chunksize=4):
        rows.extend(entries)
        points.extend(paths)
table=pd.DataFrame(rows)
table.to_csv(dest/(prefix+'rotation.csv'),index=False)
pd.DataFrame(points,columns=['trial','k','part','begin','x','y','dx','dy']).to_csv(dest/(prefix+'rotation_coordinates.csv.gz'),index=False)
print(pd.crosstab([table.group,table.part],table.status))
print('missing', sorted(set(s.index[s.group=='target'])-set(table[table.status=='passed'].trial)-set(scores[scores.complete].trial)))
