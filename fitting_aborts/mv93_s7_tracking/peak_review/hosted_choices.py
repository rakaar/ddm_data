# %% Reconcile the original selection with the recorded side-port entries.
import json, os, gzip, hashlib, subprocess, shlex
import pandas as pd
import numpy as np
from pathlib import Path
src=Path(os.environ['MV93_RUN'])
site=Path(os.environ.get('MV93_SITE_EXPORT',src/'peak_review/hosted'))
out=site/'choice-v1'
out.mkdir(parents=True,exist_ok=True)
trials=json.loads((site/'base.json').read_text())
raw=pd.read_csv('raw_data/LED7_s7.csv')
raw=raw.loc[(raw.animal==93)&(raw.session_type==7)].set_index('trial')
metadata=pd.read_csv(src/'manifest.csv').set_index('trial')
requests=[]
for trial in trials:
    t=trial['id']
    beh=raw.loc[t];cam=metadata.loc[t]
    assert beh.session==cam.session==trial['session'] and beh.success==cam.success and cam.response_poke==beh.response_poke
    assert {2:'left',3:'right'}[beh.response_poke]==cam.choice
    assert 0<beh.timed_MT<=beh.max_MT
    rt=1000*(beh.timed_fix-beh.intended_fix)
    assert abs(rt-cam.rt_ms)<1e-4 and abs(rt-trial['rt'])<.0051
    frames=gzip.decompress((site/f'frames-v1/{t}.bin').read_bytes())
    original=np.frombuffer(frames,np.uint8).reshape(-1,500,700).cumsum(axis=0,dtype=np.uint8)
    requests.append(dict(trial=t, filename=cam.filename, camera=cam.camera_csv, fps=int(cam.avi_playback_fps),
        n=int(cam.video_frames),sound=cam.camera_sound_s,scale=cam.clock_slope,trial_end=int(cam.last_frame),
        rt=rt,arrival=rt+1000*beh.timed_MT,side=cam.choice,start=trial['ref'],ms=trial['ms'],
        digest=hashlib.sha256(original.tobytes()).hexdigest()))
assert len(requests)==200 and len({r['trial'] for r in requests})==200
(out/'input.json').write_text(json.dumps(requests))
todo=[r for r in requests if not (out/f"{r['trial']}.bin").exists()]
# %% Reuse complete cached files. Only missing intervals require read access to Ganon.
ssh=['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes']
if os.getenv('MV93_SOCKET'):
    ssh+=['-S',os.environ['MV93_SOCKET']]
ssh.append('rlab@ganon')
cmd='OPENBLAS_NUM_THREADS=1 /home/rlab/raghavendra/ddm_data/.venv/bin/python -c '+shlex.quote(Path(__file__).with_name('choice_camera.py').read_text())
print('Collecting',len(todo),'of',len(requests),'from',len(set(r['filename'] for r in requests)),'files',flush=True)
if todo:
    with subprocess.Popen(ssh+[cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        p.stdin.write(json.dumps(todo).encode());p.stdin.close()
        for i in range(len(todo)):
            line=p.stdout.readline()
            if not line:raise ValueError(('ended before trial',i,p.wait()))
            meta=json.loads(line);t=meta['id']
            content=p.stdout.read(meta['size'])
            assert hashlib.sha256(content).hexdigest()==meta['sha']
            assert len(gzip.decompress(content))==len(meta['extra'])*350000
            (out/f'{t}.json').write_text(json.dumps(meta))
            tmp=out/f'{t}.partial'
            tmp.write_bytes(content)
            tmp.replace(out/f'{t}.bin')
            if i<3 or (i+1)%10==0:print(i+1,t,meta['extra'][-1],len(meta['extra']),meta['gaps'],meta['size'],flush=True)
        assert p.wait()==0

# %% Keep zero-based marks from the earlier review. The added interval begins one frame after exit.
selection=json.loads((site/'lib/coordinates.json').read_text())
entries=[]
hashes={}
for clip,r in zip(trials,requests,strict=True):
    t=clip['id']
    assert t==r['trial'] and len(clip['ms'])==len(selection[str(t)]['coords'])
    path=out/f'{t}.bin'
    result=json.loads(path.with_suffix('.json').read_text())
    assert result['id']==t and result['size']==path.stat().st_size
    assert result['sha']==hashlib.sha256(path.read_bytes()).hexdigest()
    length=len(clip['ms'])
    clip['exitFrame']=length-1
    clip['ms']+=result['extra']
    clip['choiceMs']=round(r['arrival'],3)
    clip['side']=r['side'].title()
    clip['rt']=round(r['rt'],3)
    assert clip['ms'][-2]<clip['choiceMs']<=clip['ms'][-1] and clip['ms'][length-1]<=clip['rt']<clip['ms'][length]
    assert clip['ref']+len(clip['ms'])==result['end']
    gaps=np.flatnonzero(np.diff(clip['ms'])>13)
    assert (np.diff(clip['ms'])>0).all() and len(gaps)==result['gaps']
    clip['gapAfter']=int(gaps[0]) if len(gaps) else -1
    if len(gaps):print('Gap',t,clip['ms'][gaps[0]:gaps[0]+2])
    entries.append(clip)
    hashes[t]=result['sha']
assert len(hashes)==200 and sum(len(t['ms']) for t in entries)==24093
print('Trials',len(entries),'frames',sum(len(t['ms']) for t in entries),'max lag',max(t['ms'][-1]-t['choiceMs'] for t in entries),'ms')
(site/'lib/clips.json').write_text(json.dumps(entries,separators=(',',':'))+'\n')
(site/'worker/choiceHashes.json').write_text(json.dumps(hashes,indent=2)+'\n')
