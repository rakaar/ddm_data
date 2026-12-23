# %% Separate check with local contrast subtraction, shorter time baseline and smaller patches.
from outer_setup import *
from motion import peak
from concurrent.futures import ProcessPoolExecutor
import time

# Compare the two different image representations, measuring the forward and reverse shifts independently.
def examine(t):
    g=network[t]
    raw=images(t)
    _,_,gaps=interval(t)
    xy=g[['mean_x','mean_y','left_x','left_y','right_x','right_y']].to_numpy().reshape(-1,3,2)-offset
    # Subtract slow spatial changes in illumination, retain edges. Never filter over time.
    hp=np.stack([cv2.addWeighted(a,3.,cv2.GaussianBlur(a,(21,21),4),-3.,128) for a in raw])
    rows=[]
    for step in (1,2):
        for j in range(step,len(g)):
            i=j-step
            if ((i<=gaps)&(gaps<j)).any(): continue
            for part in parts:
                p=xy[i,part]
                q=xy[j,part]
                # Independent locations and scales. Include a return check centered on the measured forward match.
                f=peak(hp[i],hp[j],p,15)
                if f is None: continue
                b=peak(raw[j],raw[i],q,12)
                if b is None or distance(f[0]+b[0])>1.5 or distance(f[0])>40: continue
                rev=peak(hp[j],hp[i],np.rint(p)+f[0],15)
                if rev is None or distance(f[0]+rev[0])>1.25: continue
                delta=(f[0]-rev[0])/2
                if distance(delta+b[0])>1.5: continue
                rows.append((t,i,j,part,*delta,*(-b[0]),min(f[1],b[1],rev[1])))
    return rows

then=time.monotonic()
with ProcessPoolExecutor(9) as pool:
    for kind in groups:
        group=s.index[s.group==kind]
        rows=[]
        for vals in pool.map(examine,group,chunksize=4):
            rows.extend(vals)
        x=pd.DataFrame(rows,columns=['trial','i','j','part','dx','dy','rx','ry','correlation'])
        x.to_csv(dest/(kind+'_detail.csv.gz'),index=False,float_format='%.6f',compression={'method':'gzip','compresslevel':2})
        print(kind,len(x),round(time.monotonic()-then,1),flush=True)
