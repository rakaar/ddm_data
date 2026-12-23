# %% Measure motion on several time scales and at three distinct areas of the headpiece.
# All links use measured images on the same side of each counter discontinuity.
from outer_setup import *
from motion import peak
from concurrent.futures import ProcessPoolExecutor
import time
boost = np.minimum(255,np.arange(256)*3).astype('uint8')
cross = np.array([[0,0],[5,0],[-5,0],[0,5],[0,-5],[4,4],[-4,-4],[4,-4],[-4,4]],dtype='float32')
params = dict(winSize=(25,25),maxLevel=2,criteria=(3,25,.01))
def compare(t):
    g=network[t]
    raw=images(t)
    bright=cv2.LUT(raw.reshape(-1,448),boost).reshape(raw.shape)
    _,_,gaps=interval(t)
    xy=g[['mean_x','mean_y','left_x','left_y','right_x','right_y']].to_numpy().reshape(-1,3,2)-offset
    results=[]
    for step in (1,3):
        for j in range(step,len(g)):
            i=j-step
            if ((i<=gaps)&(gaps<j)).any(): continue
            pts=(xy[j,:,None,:]+cross).reshape(-1,1,2).astype('float32')
            q,st,_=cv2.calcOpticalFlowPyrLK(bright[j],bright[i],pts,None,**params)
            rev,rb,_=cv2.calcOpticalFlowPyrLK(bright[i],bright[j],q,None,**params)
            good=(st.ravel()>0)&(rb.ravel()>0)&(distance((rev-pts)[:,0])<=.85)
            moves=(pts-q).reshape(3,len(cross),2)
            for part in parts:
                shifts=moves[part,good.reshape(3,-1)[part]]
                if len(shifts)<5: continue
                alt=np.median(shifts,axis=0)
                count=(distance(shifts-alt)<=1.25).sum()
                if count<5: continue
                p=xy[i,part]
                # Independent intensity registration in the forward direction, with inverse verification.
                votes=[]
                for radius in ((16,23) if part==0 else (13,18)):
                    fit=peak(raw[i],raw[j],p,radius)
                    if fit is None: continue
                    back=peak(raw[j],raw[i],np.rint(p)+fit[0],radius)
                    if back is None or distance(back[0]+fit[0])>1.25: continue
                    delta=(fit[0]-back[0])/2
                    votes.append((delta,min(fit[1],back[1])))
                if not votes: continue
                if distance(votes[0][0]-votes[-1][0])>1.75: continue
                shift=np.mean([v[0] for v in votes],axis=0)
                diff=distance(shift-alt)
                if diff>1.5 or distance(shift)>40: continue
                results.append((t,i,j,part,*shift,*alt,diff,min(v[1] for v in votes),count,len(votes)))
    return results
then=time.monotonic()
with ProcessPoolExecutor(9) as pool:
    for kind in groups:
        group=s.index[s.group==kind]
        rows=[]
        for vals in pool.map(compare,group,chunksize=4):
            rows.extend(vals)
        x=pd.DataFrame(rows,columns=['trial','i','j','part','dx','dy','rx','ry','difference','correlation','features','radii'])
        x.to_csv(dest/(kind+'_links.csv.gz'),index=False,float_format='%.6f',compression={'method':'gzip','compresslevel':2})
        print(kind,len(x),round(time.monotonic()-then,1),flush=True)
