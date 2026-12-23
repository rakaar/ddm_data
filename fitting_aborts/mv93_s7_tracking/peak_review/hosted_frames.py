# %% Recover just the approved intervals from the lossless camera cache.
import csv, gzip, hashlib, json, os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

source=Path(os.environ['MV93_RUN'])/'peak_review'
dest=Path(os.environ.get('MV93_SITE_EXPORT',source/'hosted'))
for name in ['frames-v1','lib','worker']:
    (dest/name).mkdir(parents=True,exist_ok=True)
with (source/'drive_review_20261222/manifest.csv').open() as stream:
    records={int(r['trial']):r for r in csv.DictReader(stream)}
catalog=json.loads((source/'public/catalog.json').read_text())
trials=[t for t in catalog['trials'] if not t['extra']]
assert len(trials)==len(records)==200
assert set(records)=={t['id'] for t in trials}
assert sum(t['band']==0 for t in trials)==100 and sum(t['center'] for t in trials)==194

def pack(s):
    tid=s['id']
    r=records[tid]
    data=gzip.decompress((source/f'public/clips/{tid}.gray').read_bytes())
    all_frames=np.frombuffer(data,np.uint8).reshape(-1,500,700).cumsum(axis=0,dtype=np.uint8)
    assert hashlib.sha256(all_frames.tobytes()).hexdigest()==s['digest']
    a,b=s['start'],s['end']+1
    selected=all_frames[a:b]
    meta=s['frames'][a:b]
    assert len(meta)==len(selected)==int(r['camera_frames'])
    ref=int(r['start_frame0'])
    assert [v[1] for v in meta]==list(range(ref,int(r['end_frame0'])+1))
    assert s['hi']>s['lo'] and str(s['center'])==r['center']
    trial={key:s[key] for key in ['id','band','order','session','center']}
    trial.update(rt=round(s['rt'],2),ms=[round(v[0],2) for v in meta],ref=ref)
    x,y=int(r['crop_x']),int(r['crop_y'])
    low,high=np.percentile(selected[:,y:y+120,x:x+200],[.1,99.9])
    assert abs(low-float(r['low']))<1e-6 and abs(high-float(r['high']))<1e-6
    pos=[[round(p[2],4),round(p[3],4)] for p in meta]
    for k,(size,start,key) in enumerate([(800,x,'focusX'),(480,y,'focusY')]):
        axis=[p[k+2] for p in meta]
        focus=round(((min(axis)+max(axis))/2+.5-start)*4,1)
        trial[key]=focus
        for z in [1,1.5,2.5]:
            span=size/z
            shift=min(size-span,max(0,focus-span/2))
            assert all(28 < (p[k]+.5-start)*4-shift < span-28 for p in pos)
    # Lossless temporal byte differences. The first frame always stands alone.
    delta=selected.copy()
    delta[1:]=selected[1:]-selected[:-1]
    body=gzip.compress(delta.tobytes(),compresslevel=2,mtime=0)
    out=dest/'frames-v1'/f'{tid}.bin'
    out.write_bytes(body)
    assert np.array_equal(np.frombuffer(gzip.decompress(out.read_bytes()),np.uint8).reshape(selected.shape).cumsum(axis=0,dtype=np.uint8),selected)
    return dict(trial=trial,id=tid,sha=hashlib.sha256(body).hexdigest(),size=len(body),frames=len(meta),coords=pos,detail=[x,y,low,high],full=[s['lo'],s['hi']])

# %% Write the baseline separately so appending the choice interval is repeatable.
with ProcessPoolExecutor(6) as pool:
    items=list(pool.map(pack,trials))
assert sum(t['frames'] for t in items)==4865
(dest/'lib/coordinates.json').write_text(json.dumps({t['id']:{k:t[k] for k in ['coords','full','detail']} for t in items},separators=(',',':'))+'\n')
(dest/'worker/frameHashes.json').write_text(json.dumps({t['id']:t['sha'] for t in items},indent=2)+'\n')
print('Trials',len(items),'frames',sum(i['frames'] for i in items),'bytes',sum(i['size'] for i in items),'max',max(i['size'] for i in items))
(dest/'base.json').write_text(json.dumps([t['trial'] for t in items],separators=(',',':'))+'\n')
