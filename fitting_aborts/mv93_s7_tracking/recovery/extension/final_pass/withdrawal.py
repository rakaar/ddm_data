# %% Anchor the final image from separately matched late images. Keep displacement only.
from measurements import *
records=[]
points=[]
for t in s.index:
    g=network[t]
    n=len(g)
    d=dict(trial=t,group=s.at[t,'group'],status='no_exit_anchor')
    records.append(d)
    if t not in reg or t not in meta.index or len(interval(t)[2]): continue
    anchor=meta.loc[t,['stop_x','stop_y']].to_numpy(float)
    expected=g[['mean_x','mean_y']].to_numpy()
    if not np.isfinite(anchor).all() or not g.stable.iloc[-1] or distance(anchor-expected[-1])>10: continue
    p=reg[t]
    # The forward template and backward flow have different starting images and detector locations.
    f=p[['x','y']].to_numpy()
    f=f-f[0]
    b=p[['reverse_x','reverse_y']].to_numpy()
    d.update(status='motion',drift=distance(f-(b-b[0])).max())
    if d['drift']>4: continue
    path=b-b[-1]+anchor
    movement=b-b[0]
    err=distance(path-expected)
    support=(err<=10)&g.stable.to_numpy()
    d.update(status='appearance',max_detector=max(err),median_detector=np.median(err),support=support.mean())
    if max(err)>20 or np.median(err)>10 or support.mean()<.5 or g.stable.mean()<.8 or g.ab.max()>20:continue
    # Compare reverse measurements with fresh overlapping image matches, including the first and last part of the track.
    pairs,long=scales(t)
    dr=[]
    for z,step in enumerate([3,2]):
        offset_check=movement[step:]-movement[:-step]
        links_z=long[z,step:,0]
        errors=np.maximum(distance(links_z[:,:2]-offset_check),distance(links_z[:,2:]-offset_check))
        dr.append(np.r_[np.full(step,np.nan),errors])
    check=np.vstack(dr)
    checked=np.isfinite(check[:,2:]).any(0)
    d.update(status='long_checks',lag_fraction=checked.mean(),max_lag=np.nanmax(check,initial=0))
    if checked.mean()<.8 or d['max_lag']>2.5:continue
    # Require a second scale or independent intensity representation to corroborate each of the measured steps.
    steps=pairs[:,1:,0,:2]
    diff=distance(steps-np.diff(movement,axis=0))
    match=np.where(np.isfinite(diff),diff,np.inf).min(0)
    d.update(status='step_checks',worst_step=max(match))
    if max(match)>1.5:continue
    d['status']='passed'
    if t in observed:
        d['reference_err']=distance(movement-observed[t][['dx_from_reference','dy_from_reference']].to_numpy()).max()
    points.extend((t,k,0,0,*pt,*u) for k,(pt,u) in enumerate(zip(path,movement)))
results=pd.DataFrame(records)
results.to_csv(dest/'withdrawal.csv',index=False)
pd.DataFrame(points,columns=['trial','k','part','begin','x','y','dx','dy']).to_csv(dest/'withdrawal_coordinates.csv.gz',index=False)
print(pd.crosstab(results.group,results.status).to_string())
print(results.groupby('group').reference_err.quantile([.50,.95,1]))
prior=pd.read_csv(dest/'segments.csv')
extra=pd.read_csv(dest/'rotation.csv')
old=set(prior.query('part==0 and complete').trial)|set(extra.query("part==0 and status=='passed'").trial)
print('extra',len(set(results.query("group=='target' and status=='passed'").trial)-old))
