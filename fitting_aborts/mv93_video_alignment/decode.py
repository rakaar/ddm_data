# %% Cache grayscale arrays locally to allow repeatable frame inspection without additional SSH reads.
import os, shutil, subprocess, json
from pathlib import Path
import numpy as np
from concurrent.futures import ThreadPoolExecutor

# %% Parameters
cache=Path(os.environ.get('MV93_CACHE','/tmp/mv93_s7_clips'))
ffmpeg=os.environ.get('MV93_FFMPEG',shutil.which('ffmpeg'))

def decode(path):
    if path.with_suffix('.npy').exists():return
    cmd=[ffmpeg,'-loglevel','error','-nostdin','-threads','1','-i',str(path.with_suffix('.h264')),
         '-threads','1','-f','rawvideo','-pix_fmt','gray','-']
    frames=np.frombuffer(subprocess.check_output(cmd),np.uint8).reshape(-1,125,175)
    assert len(frames)==len(json.loads(path.read_text())['times']),path
    np.save(path.with_suffix('.npy'),frames)
with ThreadPoolExecutor(max_workers=4) as pool:
    list(pool.map(decode,sorted(cache.glob('*.json'))))
