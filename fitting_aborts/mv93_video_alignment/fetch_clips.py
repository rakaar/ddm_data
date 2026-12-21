# %% Use an existing SSH connection or key. Store short evaluation clips outside the repository.
from pathlib import Path
import base64, json, os, shlex, subprocess
import pandas as pd

# %% Parameters
here = Path(__file__).resolve().parent
cache = Path(os.environ.get('MV93_CACHE','/tmp/mv93_s7_clips'))
cache.mkdir(exist_ok=True,parents=True)
ssh = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes']
if 'MV93_SOCKET' in os.environ:
    ssh += ['-S',os.environ['MV93_SOCKET']]
remote_python = '/home/rlab/raghavendra/ddm_data/.venv/bin/python'

# %% Transfer the code and requests without copying the label table to the video host.
req = pd.read_csv(here/'outputs'/'clip_requests.csv',float_precision='round_trip')
req = req[~req.trial.map(lambda t: (cache/f'{t}.json').exists())]
if len(req):
    code = (here/'read_clips.py').read_text()
    remote = 'OPENBLAS_NUM_THREADS=1 '+remote_python+' -c '+shlex.quote(code)
    with subprocess.Popen(ssh+['rlab@ganon',remote],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True) as proc:
        proc.stdin.write(req.to_csv(index=False))
        proc.stdin.close()
        for i,line in enumerate(proc.stdout):
            record = json.loads(line)
            t = record['trial']
            (cache/f'{t}.h264').write_bytes(base64.b64decode(record.pop('video')))
            (cache/f'{t}.json').write_text(json.dumps(record))
            if i%20==0:print(i+1, 'of',len(req),flush=True)
        assert proc.wait()==0
