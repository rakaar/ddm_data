# %% Short-baseline tracking of a marker independently of any occlusion of its opposite fitting.
from outer_setup import *
from motion import peak
from concurrent.futures import ProcessPoolExecutor
prefix='additional_' if outer_only else ''
scores=pd.read_csv(dest/(prefix+'segments.csv'))
rot=pd.read_csv(dest/(prefix+'rotation.csv'))
existing=set(map(tuple,scores[scores.complete][['trial','part']].values))|set(map(tuple,rot[rot.status=='passed'][['trial','part']].values))
if not outer_only:
    existing.update((t,0) for t in pd.read_csv(dest/'withdrawal.csv').query("status=='passed'").trial)
det=outer if outer_only else pd.read_csv(base/'fittings.csv.gz')
fits={t:g for t,g in det[det.trial.isin(s.index)].groupby('trial',sort=False)}
grid=np.mgrid[-6:7:3,-6:7:3].reshape(2,-1).T.astype('float32')
boost=np.minimum(255,np.arange(256)*3).astype('uint8')
def match(a,b,c,win):
    p=(c+grid).astype('float32').reshape(-1,1,2)
    opts=dict(winSize=(win,win),maxLevel=2,criteria=(3,25,.01))
    q,st,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,**opts)
    r,rb,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,**opts)
    good=(st.ravel()>0)&(rb.ravel()>0)&(distance((p-r)[:,0])<=.75)
    if good.sum()<14:return
    steps=(q-p)[good,0]
    med=np.median(steps,axis=0)
    if (distance(steps-med)<=1.25).sum()<14 or distance(med)>40:return
    # Compare measured texture directly on these two frames, without allowing translation to be reset by a detector.
    x=cv2.getRectSubPix(a,(19,19),tuple(c))
    y=cv2.getRectSubPix(b,(19,19),tuple(c+med))
    if min(x.std(),y.std())<3:return
    corr=cv2.matchTemplate(x,y,cv2.TM_CCOEFF_NORMED).item()
    if corr>=.80:return med,corr
def trial(t):
    if all((t,k) in existing for k in parts):return [],[]
    g=network[t]
    n=len(g)
    _,_,gap=interval(t)
    if len(gap) or n<3:return [],[]
    raw=images(t)
    boosted=cv2.LUT(raw.reshape(-1,448),boost).reshape(raw.shape)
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
        if (p<12).any() or (p>[435,243]).any():continue
        r['status']='links'
        one=[np.zeros(2)]
        two=[np.zeros(2)]
        quality=[1.]
        for i in range(1,n):
            x=match(raw[i-1],raw[i],p[i-1],15)
            y=match(boosted[i],boosted[i-1],p[i],23)
            if x is None or y is None or distance(x[0]+y[0])>1.5:break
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
        # The longer baseline uses normalized cross-correlation with an unrestricted local search.
        errors=[]
        for i in range(2,n):
            x=peak_match(raw[i-2],raw[i],p[i-2],13)
            if x is None:continue
            y=peak_match(raw[i],raw[i-2],np.rint(p[i-2])+x[0],13)
            if y is not None and distance(x[0]+y[0])<=1.5:
                errors.append(distance((x[0]-y[0])/2-(a[i]-a[i-2])))
        r.update(status='indirect',lag_fraction=len(errors)/(n-2),max_lag=max(errors,default=np.inf))
        if r['lag_fraction']<.80 or r['max_lag']>2.5:continue
        r['status']='passed'
        points.extend((t,i,k,0,*pt,*u) for i,(pt,u) in enumerate(zip(loc+offset,a)))
    return records,points
peak_match=peak
rows,points=[],[]
with ProcessPoolExecutor(8) as pool:
    for entries,paths in pool.map(trial,s.index,chunksize=4):
        rows.extend(entries)
        points.extend(paths)
table=pd.DataFrame(rows)
table.to_csv(dest/(prefix+'local.csv'),index=False)
pd.DataFrame(points,columns=['trial','k','part','begin','x','y','dx','dy']).to_csv(dest/(prefix+'local_coordinates.csv.gz'),index=False)
print(pd.crosstab([table.group,table.part],table.status))
print(table[table.status=="passed"].trial.nunique(),"trials")
