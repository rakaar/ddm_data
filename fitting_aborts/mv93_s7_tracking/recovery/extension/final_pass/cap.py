# %% Measure the visible inner cap in 30675 by its silhouette. Direct observations, independent of accumulated image shifts.
from cohort import *
t=30675
raw=images(t)
p=pd.read_csv(dest/'hub_marks.csv').to_numpy()
assert not len(interval(t)[2])
y,x=np.mgrid[-20:21,-20:21]
coordinates=np.stack([x,y],2)
cases=[]
for threshold in [32,36,40]:
    for radius in [14,16]:
        masks=np.array([(cv2.getRectSubPix(frame,(41,41),tuple(pt-offset))>=threshold)&(x*x+y*y<=radius**2) for frame,pt in zip(raw,p)])
        areas=masks.sum((1,2))
        xy=p+(masks[...,None]*coordinates).sum((1,2))/areas[:,None]
        disp=xy-xy[0]
        cases.append(pd.DataFrame(dict(trial=t,k=range(len(p)),threshold=threshold,radius=radius,area=areas,x=xy[:,0],y=xy[:,1],
            dx=disp[:,0],dy=disp[:,1],from_mark=distance(p-xy))))
d=pd.concat(cases)
d.to_csv(dest/'cap_silhouette.csv',index=False)
h=d[(d.threshold==36)&(d.radius==16)]
u=h[['dx','dy']].values
v=d[['dx','dy']].values.reshape(-1,len(p),2)
other=pd.read_csv(dest/'targeted_options.csv').query("name=='inner_cap'")
w=other[['dx','dy']].values.reshape(-1,len(p),2)
errs=distance(w-u).max(1)
print('threshold and radius variation',distance(v[:,None]-v).max(),'area',d.area.min(),d.area.max(),'mark error',h.from_mark.max(),'displacement check',distance((p-p[0])-u).max(),'patch vs centroid',errs)
assert distance(v[:,None]-v).max()<=4 and distance((p-p[0])-u).max()<=4 and (errs<=4).sum()>=2
h.to_csv(dest/'cap_selection.csv',index=False)
