# %% Request only uncached trials. The filename includes both frame boundaries.
import json, os, shlex, subprocess, sys
from pathlib import Path
import pandas as pd

here = Path(__file__).resolve().parent
out = Path(os.environ['MV93_RUN'])
clips = out/'clips'
clips.mkdir(exist_ok=True)
split = sys.argv[1] if len(sys.argv)>1 else 'pilot'
d = pd.read_csv(out/'manifest.csv')
if split=='pilot':
    d = d[d.split.isin(['prior','test'])].sort_values(['split','filename','trial'])
elif split!='all':
    d = d[d.split==split]
assert len(d)
paths = {r.trial:clips/f'{r.trial}_{r.start}_{r.end}.mkv' for r in d.itertuples()}
todo = d[~d.trial.map(lambda t: paths[t].exists())]
packets = '--packets' in sys.argv
if packets:
    from concurrent.futures import ThreadPoolExecutor
    from packet_cache import cache_packets
    pool = ThreadPoolExecutor(4)
print('Requesting',len(todo),'of',len(d),flush=True)
ssh = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes']
if os.getenv('MV93_SOCKET'):
    ssh += ['-S',os.environ['MV93_SOCKET']]
cmd = '/home/rlab/raghavendra/ddm_data/.venv/bin/python -c '+shlex.quote((here/'extract.py').read_text())
for i in range(0,len(todo),128):
    batch = todo.iloc[i:i+128][['filename','start','end','trial','avi_playback_fps']]
    if packets:
        batch = batch.assign(packets=True)
        jobs = []
    with subprocess.Popen(ssh+['rlab@ganon',cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
        p.stdin.write(json.dumps(batch.to_dict('records')).encode())
        p.stdin.close()
        for j,t in enumerate(batch.trial):
            trial,n,*info = json.loads(p.stdout.readline())
            assert trial==t and 0<n<100_000_000
            buf = p.stdout.read(n)
            assert len(buf)==n
            path = paths[t]
            if packets:
                jobs.append(pool.submit(cache_packets,(path,buf,*info)))
                if len(jobs)>=8 or j+1==len(batch):
                    with (out/'pixel_checks.tsv').open('a') as log:
                        for job in jobs:
                            name,digest = job.result()
                            print(name,digest,sep='\t',file=log)
                    jobs.clear()
            else:
                path.with_suffix('.tmp').write_bytes(buf)
                path.with_suffix('.tmp').replace(path)
            if j%10==0 or j+1==len(batch):
                print(i+j+1,t,flush=True)
        assert p.wait()==0

if packets:
    pool.shutdown()
