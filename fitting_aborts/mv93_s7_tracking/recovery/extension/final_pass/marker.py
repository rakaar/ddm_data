# %% Targeted follow-up. Screen left corresponds to the model's right fitting.
# Check a specific exposed feature against the actual frame at two scales and two time baselines.
from cohort import *
focus=[24524,27929,29028,30501,30675,33099,33508,33736,35093]
# Chosen from the inspection sheets. These feature tracks cannot be combined with center-region data.
choices={24524:['inner'],27929:['left','right'],29028:['left','right'],30501:['right'],30675:['right','left'],33099:['right'],33508:['right'],33736:['right'],35093:['right','left']}
def local(a,b,p,q,rad):
    # The search window is limited to ±10 pixels around the second estimate, rejecting peaks on its edge.
    w=rad*2+1
    x=cv2.getRectSubPix(a,(w,w),tuple(p))
    y=cv2.getRectSubPix(b,(w+20,w+20),tuple(q))
    if x.std()<3:return None
    score=cv2.matchTemplate(y,x,cv2.TM_CCOEFF_NORMED)
    _,best,_,(u,v)=cv2.minMaxLoc(score)
    if min(u,v,20-u,20-v)==0 or best<.80:return None
    l=np.array([score[v,u-1],score[v-1,u]],float)
    r=np.array([score[v,u+1],score[v+1,u]],float)
    den=2*best-l-r
    if den.min()<=1.e-6:return None
    return q-p+np.array([u-10,v-10])+.5*(r-l)/den,best
def probe(a,b,p,q,rad):
    f=local(a,b,p,q,rad)
    r=local(b,a,q,p,rad+2)
    if f is None or r is None or distance(f[0]+r[0])>1.5:return None
    return f[0],-r[0],min(f[1],r[1])
rows=[]
tracks=[]
choices[27929]+= ['right_edge','spring']
choices[30675]+= ['right_edge','inner_cap']
choices[33508]+= ['right_edge']
choices[35093]+= ['right_edge','spring']
for t in focus:
    assert not len(interval(t)[2])
    raw=images(t)
    g=network[t]
    n=len(g)
    # Clip very bright cable reflections, using the same fixed transformation across time.
    for name in choices[t]:
        if name=='right_edge':
            ref=g[['right_x','right_y']].to_numpy()-offset+[-6.,5.]
        elif name=='inner_cap':
            ref=pd.read_csv(dest/'hub_marks.csv').to_numpy()-offset
        elif name=='spring':
            # Visually selected coiled section, to the lower right of the halfway point in trial 35093.
            ref=pd.read_csv(dest/'coil_marks.csv').to_numpy()-offset if t==35093 else .5*(g[['left_x','left_y']].to_numpy()+g[['mean_x','mean_y']].to_numpy())-offset+[14.,4.]
        else:
            ref=(g[[name+'_x',name+'_y']].to_numpy() if name!='inner' else np.full((n,2),[355.,421.]))-offset
        for rad in [11,8,15]:
            for gain in [4,8]:
                img=cv2.LUT(raw.reshape(-1,448),np.minimum(np.arange(256)*gain,255).astype('uint8')).reshape(raw.shape)
                row=dict(trial=t,name=name,radius=rad,gain=gain,status='links')
                rows.append(row)
                f=[np.zeros(2)]
                r=[np.zeros(2)]
                quality=[1.]
                for j in range(1,n):
                    k=probe(img[j-1],img[j],ref[j-1],ref[j],rad)
                    if k is None:break
                    f.append(k[0]); r.append(k[1]); quality.append(k[2])
                row['links']=len(f)-1
                if len(f)!=n:continue
                one=np.cumsum(f,0)
                two=np.cumsum(r,0)
                points=ref[0]+one
                error=distance(points-ref)
                row.update(status='motion',drift=distance(one-two).max(),max_detector=error.max(),min_corr=min(quality))
                if row['drift']>4 or error.max()>10 or distance(np.diff(one,axis=0)).max()>40:continue
                err=[]
                for j in range(2,n):
                    k=probe(img[j-2],img[j],points[j-2],points[j],rad+1)
                    if k is not None:err.append(distance((k[0]+k[1])/2-(one[j]-one[j-2])))
                row.update(status='long',max_lag=max(err,default=np.inf),lag_fraction=len(err)/(n-2))
                if row['max_lag']>2.5 or row['lag_fraction']<.8:continue
                row['status']='passed'
                tracks.extend((t,j,name,rad,gain,*pt,*u) for j,(pt,u) in enumerate(zip(points+offset,one)))
table=pd.DataFrame(rows)
table.to_csv(dest/'targeted_checks.csv',index=False)
pd.DataFrame(tracks,columns=['trial','k','name','radius','gain','x','y','dx','dy']).to_csv(dest/'targeted_options.csv',index=False)
print(table.groupby(['trial','name']).agg(passed=('status',lambda a:(a=='passed').sum()),links=('links','max'),drift=('drift','min'),max_detector=('max_detector','min'),max_lag=('max_lag','min')).round(2))
