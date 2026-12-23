# %% Select the most representative observed candidate. Preserve uncertainty across parameters.
from cohort import *
data=pd.read_csv(dest/'targeted_options.csv')
audit=[]
paths=[]
for t,h in data.groupby('trial'):
    n=len(network[t])
    if t==30675:
        h=h[h.name=='inner_cap']
    assert h.name.nunique()==1
    v=h[['dx','dy']].to_numpy().reshape(-1,n,2)
    assert len(v)>=2
    delta=distance(v[:,None]-v).max(2)
    index=delta.sum(1).argmin()
    g=h.iloc[n*index:n*(index+1)].copy()
    check=delta[index].max()
    if t==30675:
        # Separate segmentation measurement. Keep the disagreed edge and patch options as diagnostics.
        g=pd.read_csv(dest/'cap_selection.csv').assign(name='cap_silhouette',gain=np.nan)
        check=distance(v-g[['dx','dy']].values).max()
    print(t,len(v),delta.max().round(2),check.round(2))
    audit.append(dict(trial=t,feature=g.name.iloc[0],n=n,radius=g.radius.iloc[0],gain=g.gain.iloc[0],n_pass=len(v),
                  maximum_pair=delta.max(),max_from_selected=check))
    paths.append(g)
    a=[]
    for i,point in enumerate(g[['x','y']].to_numpy()):
        crop=cv2.getRectSubPix(images(t)[i],(63,63),tuple(point-offset))
        tile=cv2.cvtColor(cv2.convertScaleAbs(crop,alpha=4),cv2.COLOR_GRAY2BGR)
        cv2.circle(tile,(31,31),10,(0,245,200),1)
        cv2.putText(tile,str(i),(1,10),0,.30,(255,255,255),1)
        a.append(tile)
    a+=[np.zeros_like(a[0]) for _ in range(-len(a)%14)]
    cv2.imwrite(str(dest/f'marker_{t}.png'),np.vstack([np.hstack(a[i:i+14]) for i in range(0,len(a),14)]))
pd.DataFrame(audit).to_csv(dest/'targeted_audit.csv',index=False)
pd.concat(paths).to_csv(dest/'targeted_paths.csv',index=False)
