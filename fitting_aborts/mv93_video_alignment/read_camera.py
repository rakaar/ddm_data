# %% Run on Ganon to print the camera metadata summary to standard output.
# Substitute the matching MV90 file for the August 22 comparison if needed.
from pathlib import Path
import numpy as np, json, datetime as dt
root=Path('/mnt/disk1/Rat_Videos/sleap/videos/setup3')
def stamp(p):return dt.datetime.strptime(p.stem[-19:],'%Y-%m-%dT%H_%M_%S')
m={stamp(p):p for p in root.glob('cam_metadata_*.csv')}
for p in sorted(root.glob('video_MV93_*.avi')):
 s=stamp(p)
 if s<dt.datetime(2024,7,24):continue
 z=min(m,key=lambda t:abs((s-t).total_seconds()))
 assert abs((z-s).total_seconds())<=3
 try:
  r=np.loadtxt(m[z],delimiter=',',dtype=np.int64)
 except Exception as e:
  print(json.dumps(dict(file=p.name,error=str(e))),flush=True);continue
 a=r[:,2]
 t=(a>>25)+((a>>12)&8191)/8000
 dif=np.diff(t);dif[dif<0]+=128
 ts=np.r_[0,np.cumsum(dif)]
 delta=np.diff(r[:,1])
 gaps=np.where((dif>0.013)|(delta!=1))[0]
 rec=dict(file=p.name,meta=m[z].name,rows=len(r),span=round(float(ts[-1]),6),med=float(np.median(dif)),maxdt=float(dif.max()),mindt=float(dif.min()),counter_skip=int(np.sum(delta!=1)),counter_max=int(delta.max()),counter_min=int(delta.min()),gaps=[[int(i),round(ts[i],6),round(ts[i+1],6),int(delta[i])] for i in gaps[:20000]])
 for k in [0,3]:
  a=r[:,k]
  j=np.flatnonzero(a[1:]!=a[:-1])+1
  rec['changes'+str(k)]=len(j)
  rec['values'+str(k)]=np.unique(a)[:15].tolist()
  rec['edges'+str(k)]=[[int(i),round(ts[i],6),int(a[i])] for i in np.r_[0,j[:12000]]]
 print(json.dumps(rec),flush=True)
