# %% Read the camera timestamps for each file and decode the scheduled sound through choice.
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import sys, subprocess, gzip, hashlib, json, itertools
root=Path('/mnt/disk1/Rat_Videos/sleap/videos/setup3')
requests=json.load(sys.stdin)
def extract(r):
    t=r['trial']
    start=r['start'];split=start+len(r['ms']);end=r['end']
    cmd=['ffmpeg','-nostdin','-loglevel','error','-threads','1','-ss',f"{start/r['fps']:.9f}",
      '-i',str(root/r['filename']),'-frames:v',str(end-start),'-pix_fmt','gray','-threads','1','-f','rawvideo','-']
    raw=subprocess.check_output(cmd)
    assert len(raw)==(end-start)*350000,t
    assert hashlib.sha256(memoryview(raw)[:(split-start)*350000]).hexdigest()==r['digest'],('overlap',t)
    a=np.frombuffer(raw,np.uint8,offset=(split-start)*350000).reshape(-1,350000)
    delta=a.copy()
    np.subtract(a[1:],a[:-1],out=delta[1:])
    packet=gzip.compress(memoryview(delta),compresslevel=2,mtime=0)
    meta=dict(id=t,extra=r['extra'],size=len(packet),sha=hashlib.sha256(packet).hexdigest(),gaps=r['gaps'],end=end)
    return (json.dumps(meta)+'\n').encode()+packet
for name,rows in itertools.groupby(sorted(requests,key=lambda r:r['camera']),key=lambda r:r['camera']):
    rows=list(rows)
    counter,stamps=np.loadtxt(root/name,delimiter=',',dtype=np.int64,usecols=[1,2],unpack=True)
    ts=(stamps>>25)+((stamps>>12)&8191)/8000
    dt=np.diff(ts)
    dt[dt<0]+=128
    secs=np.r_[0,np.cumsum(dt)][:rows[0]['n']]
    assert np.all(np.diff(secs)>0) and abs(len(stamps)-rows[0]['n'])<=2,name
    for r in rows:
        a=r['start'];b=a+len(r['ms'])
        end=int(secs.searchsorted(r['sound']+r['arrival']/1000/r['scale']))+1
        assert a<b<end<=len(secs) and end-1<=r['trial_end'],(r['trial'],end,r['trial_end'])
        ms=(secs[a:end]-r['sound'])*1000*r['scale']
        assert np.allclose(ms[:b-a],r['ms'],rtol=0,atol=.0051) and ms[b-a-1]<=r['rt']<ms[b-a],r['trial']
        assert ms[-2]<r['arrival']<=ms[-1]
        r['end']=end
        r['extra']=ms[b-a:].round(3).tolist()
        r['gaps']=int(((np.diff(counter[a:end])!=1)|(np.diff(ms)>13)).sum())
print('Camera timing verified. Extending',len(requests),'trials',sum(len(r['extra']) for r in requests),'frames,',sum(r['gaps'] for r in requests),'gaps',file=sys.stderr,flush=True)
with ThreadPoolExecutor(4) as pool:
    seq=sorted(requests,key=lambda r:(r['filename'],r['start']))
    for i in range(0,len(seq),8):
        for result in pool.map(extract,seq[i:i+8]):
            sys.stdout.buffer.write(result)
            sys.stdout.buffer.flush()
