# %% Evaluate center-region and outer fitting measurements separately, in a fixed order.
from measurements import *
from concurrent.futures import ProcessPoolExecutor
def score(t):
    g=network[t]
    n=len(g)
    _,_,gaps=interval(t)
    h=None if outer_only else starts.loc[t]
    pos=g[['mean_x','mean_y','left_x','left_y','right_x','right_y']].to_numpy().reshape(n,3,2)
    geom=None if outer_only else g[['cx','cy']].to_numpy()
    central=np.zeros(n,dtype=bool) if outer_only else g.stable.to_numpy()
    clear=None if outer_only else g.clear.to_numpy()
    f=fittings[t]
    left=((f.left_flip<=10)&(f.left_mass>=.7)).to_numpy()
    right=((f.right_flip<=10)&(f.right_mass>=.7)).to_numpy()
    width=distance(pos[:,1]-pos[:,2])
    good=np.stack([central,left,right],1)
    pairs,long=scales(t)
    records=[]
    points=[]
    for a0,b0 in zip(np.r_[0,gaps+1],np.r_[gaps+1,n]):
        if a0>=b0: continue
        for part in parts:
            a=a0
            while a<b0-1:
                options=[]
                for mode in [0,1,2]:
                    # The mixed path takes the raw measurement whenever available, falling back only at a missing link.
                    if mode<2:
                        shifts=pairs[mode,a:b0,part].copy()
                    else:
                        shifts=pairs[0,a:b0,part].copy()
                        empty=~np.isfinite(shifts[:,0])
                        shifts[empty]=pairs[1,a:b0,part][empty]
                    shifts[0]=0
                    track=shifts[:,:2].cumsum(0)
                    reverse=shifts[:,2:].cumsum(0)
                    drift=distance(track-reverse)
                    err=np.full((2,len(shifts)),np.nan)
                    for l,step in enumerate([3,2]):
                        z=long[l,a+step:b0,part]
                        if len(z):
                            expected=track[step:]-track[:-step]
                            err[l,step:]=np.maximum(distance(expected-z[:,:2]),distance(expected-z[:,2:]))
                    usable=(drift<=4)&(distance(shifts[:,:2])<=40)&(np.nan_to_num(err,nan=0).max(0)<=2.5)
                    location=pos[a:b0,part]
                    if part==0:
                        start=location[0]
                        seed='detector'
                        if a==0 and np.isfinite(h.x):
                            start=np.array([h.x,h.y])
                            seed=h.seed
                        elif clear[a] and distance(geom[a]-start)<=10:
                            start=geom[a]
                            seed='geometry'
                        elif not good[a,part]:
                            continue
                        model=distance(start+track-location)
                        geo=distance(start+track-geom[a:b0])
                        valid=good[a:b0,0]
                        usable &= (model<=20)&(g.ab.to_numpy()[a:b0]<=20)
                        # A full track also needs agreement with a second image-based check of identity.
                        checks=(valid&(model<=10))|(clear[a:b0]&(geo<=10))
                        if not ((valid[0] and model[0]<=10) or (clear[a] and geo[0]<=10)): continue
                    else:
                        start=location[0]
                        seed='outer_marker'
                        model=distance(start+track-location)
                        valid=good[a:b0,part]
                        checks=valid&(model<=10)
                        usable &= (model<=20)&(width[a:b0]>=80)&(width[a:b0]<=150)
                        if not checks[0]: continue
                    # A prefix stops at the first unreliable link. Never splice across missing links.
                    m=np.flatnonzero(~usable)
                    stop=m[0] if len(m) else len(track)
                    if stop<2: continue
                    for size in range(stop,1,-1):
                        lag_fraction=np.isfinite(err[:,2:size]).any(0).mean() if size>=3 else 1.
                        if lag_fraction<.8 or (size<3 and not np.isfinite(pairs[:,a+1,part]).all()): continue
                        if valid[:size].mean()<.8: continue
                        if part:
                            if checks[:size].mean()<.9 or not checks[size-1]:continue
                        else:
                            if np.median(model[:size])>10 and np.median(geo[:size])>10: continue
                            if checks[:size].mean()<.5: continue
                        end=a+size
                        name=['multiscale','contrast','mixed'][mode]
                        d=dict(trial=t,group=s.at[t,'group'],part=part,begin=a,end=end-1,length=size,
                            complete=a==0 and end==n and not len(gaps),method=name,seed=seed,
                            drift=drift[:size].max(),max_lag=np.nanmax(err[:,:size],initial=0),lag_fraction=lag_fraction,
                            max_detector=model[:size].max(),support=checks[:size].mean(),median_detector=np.median(model[:size]))
                        options.append((d,start+track[:size],track[:size]))
                        break
                if not options:
                    a+=1
                    continue
                d,path,delta=max(options,key=lambda x:x[0]['length'])
                size=len(path)
                d['alternative_max']=max([distance(delta-u).max() for row,_,u in options if row['method']!=d['method'] and len(u)==size],default=np.nan)
                if part==0:
                    if t in reg:
                        orig=reg[t][['x','y']].to_numpy()[a:a+size]
                        d['prior_delta']=distance(delta-(orig-orig[0])).max()
                        d['prior_drift']=reg[t].relative_difference.max()
                    if t in observed:
                        ref=observed[t][['dx_from_reference','dy_from_reference']].to_numpy()[a:a+size]
                        d['reference_err']=distance(delta-(ref-ref[0])).max()
                records.append(d)
                points.extend((t,k,part,a,*p,*u) for k,p,u in zip(range(a,a+size),path,delta))
                a+=size
    return records,points

rows,points=[],[]
with ProcessPoolExecutor(7) as pool:
    for entries,paths in pool.map(score,s.index,chunksize=4):
        rows.extend(entries)
        points.extend(paths)
segments=pd.DataFrame(rows)
prefix='additional_' if outer_only else ''
segments.to_csv(dest/(prefix+'segments.csv'),index=False)
pd.DataFrame(points,columns=['trial','k','part','begin','x','y','dx','dy']).to_csv(dest/(prefix+'segment_coordinates.csv.gz'),index=False)
full=segments[segments.complete]
print(pd.crosstab([full.group,full.part],full.method))
if not outer_only: print(full[full.part==0].groupby('group')[['reference_err','alternative_max','prior_delta','drift','max_detector']].quantile([.50,.95,1]).round(2))
print('target coverage',full[full.group=='target'].trial.nunique())
print('missing', sorted(set(s.index[s.group=='target'])-set(full.trial)))
