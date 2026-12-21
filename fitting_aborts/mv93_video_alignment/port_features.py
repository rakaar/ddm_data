# %% Finer view of the center port, pooled in small blocks to reduce pixel noise.
import os, numpy as np
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
cache=Path(os.environ.get('MV93_CACHE','/tmp/mv93_s7_clips'))

def extract(p):
    t = np.load(p)['t']
    img = np.load(str(p).replace('_features.npz','.npy'),mmap_mode='r')
    port = np.minimum(img[:,95:115,80:110],90).astype(np.float32)
    baseline = np.median(port[(t>=-.090)&(t<=-.020)],axis=0)
    blocks=[]
    for diff in (port,np.minimum(abs(port-baseline),30),np.minimum(abs(port-np.roll(port,5,axis=0)),30)):
        blocks.append(diff.reshape(len(t),4,5,6,5).mean(axis=(2,4)).reshape(len(t),-1))
    np.save(str(p).replace('_features.npz','_port.npy'),np.hstack(blocks))
with ThreadPoolExecutor(max_workers=5) as pool:
    list(pool.map(extract,cache.glob('*_features.npz')))
