# %% Obtain a reference from pre-sound images. Never use post-onset tracking to choose the starting point.
from cohort import *
from concurrent.futures import ProcessPoolExecutor
old = pd.concat([pd.read_csv(out/'recovery'/(k+'_checks.csv')) for k in ('optical','precheck','template')]).drop_duplicates('trial',keep='last').set_index('trial')
def locate(t):
    g = network[t]
    mid = g.loc[0,['mean_x','mean_y']].to_numpy(float)
    geometry = g.loc[0,['cx','cy']].to_numpy(float)
    valid = g.stable.iloc[0]
    start = meta.loc[t,['start_x','start_y']].to_numpy(float) if t in meta.index else np.full(2,np.nan)
    rec = dict(trial=t,group=s.at[t,'group'],seed='unverified',x=np.nan,y=np.nan,stable=valid)
    # First choice is an earlier multi-image estimate, also available on held-out controls.
    if np.isfinite(start).all() and valid:
        rec.update(seed='pre_consensus',x=start[0],y=start[1])
    elif s.at[t,'group']!='control' and t in old.index and old.at[t,'seed'] in ('base','wide','template','image_pre'):
        point = old.loc[t,['anchor_x','anchor_y']].to_numpy(float)
        if distance(point-mid)<=10 or (g.clear.iloc[0] and distance(point-geometry)<=10):
            rec.update(seed='previous_anchor',x=point[0],y=point[1])
    if rec['seed']=='unverified':
        # Reproject up to 100 ms of earlier detections with a short-step optical flow validated in both directions.
        a = np.load(base/'pre'/f'{t}.npy')
        p = previous[t]
        raw = np.concatenate([a,images(t)[:1]])
        ref = mid if valid or not g.clear.iloc[0] else geometry
        point = (ref-offset).astype('float32').reshape(1,1,2)
        estimates = []
        opts = dict(winSize=(31,31),maxLevel=2)
        for k in range(len(a)-1,-1,-1):
            q,st,_ = cv2.calcOpticalFlowPyrLK(raw[k+1],raw[k],point,None,**opts)
            back,rb,_ = cv2.calcOpticalFlowPyrLK(raw[k],raw[k+1],q,None,**opts)
            if not (st.item() and rb.item() and distance((back-point).ravel())<=.75 and distance((q-point).ravel())<=25):
                break
            point = q
            if p.stable.iloc[k]:
                v = p.iloc[k][['x','y']].to_numpy(float)
                estimates.append(v-point.ravel()-offset+ref)
        if len(estimates)>=3:
            med = np.median(estimates,axis=0)
            use = distance(np.asarray(estimates)-med)<=5
            if use.sum()>=3 and use.mean()>=.7:
                med = np.median(np.asarray(estimates)[use],axis=0)
                if (valid and distance(med-mid)<=10) or (g.clear.iloc[0] and distance(med-geometry)<=10):
                    rec.update(seed='optical_pre',x=med[0],y=med[1])
    rec['model_delta'] = distance(mid-[rec['x'],rec['y']])
    rec['geometry_delta'] = distance(geometry-[rec['x'],rec['y']])
    return rec
with ProcessPoolExecutor(6) as pool:
    entries = pd.DataFrame(list(pool.map(locate,s.index,chunksize=8))).set_index('trial')
entries.to_csv(dest/'starts.csv')
print(pd.crosstab(entries.group,entries.seed))
gaps = []
for t in s.index:
    i,j,inds = interval(t)
    h = camera[t]
    for k in inds+i:
        gaps.append(dict(trial=t,frame0=h['start']+k,frame_after=h['start']+k+1,missing=h['counter'][k+1]-h['counter'][k]-1,
            before_ms=h['time_ms'][k],after_ms=h['time_ms'][k+1],rt_ms=s.at[t,'rt_ms'],counter=h['counter'][k],next_counter=h['counter'][k+1],file=s.at[t,'camera_csv']))
pd.DataFrame(gaps).to_csv(dest/'camera_gaps.csv',index=False)
assert {g['trial'] for g in gaps}=={18851,19768}
