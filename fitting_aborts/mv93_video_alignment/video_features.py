# %% All image features for each clip, independent of stored RT and choice.
from pathlib import Path
import numpy as np
import pandas as pd
import os, json
from concurrent.futures import ThreadPoolExecutor

here = Path(__file__).resolve().parent
cache = Path(os.environ.get('MV93_CACHE','/tmp/mv93_s7_clips'))
requests = pd.read_csv(here/'outputs'/'clip_requests.csv')

# %% Pool changes by region. The three ports are at the bottom of the overhead image.
def extract(trial):
    rec = json.loads((cache/f'{trial}.json').read_text())
    t = np.asarray(rec['times'])
    img = np.load(cache/f'{trial}.npy',mmap_mode='r')
    assert len(img)==len(t) and np.all(np.diff(t)>0)
    # Bound the influence of the bright reflective cable. Anchor the reference image
    # shortly before sound when the rat normally occupies the center port.
    roi = np.minimum(img[:,60:125,25:165],90).astype(np.float32)
    baseline = np.median(roi[(t>=-.090)&(t<=-.020)],axis=0)
    regions = [(25,60,45,95), (32,56,60,85), (38,55,64,80),
               (12,43,50,90), (25,62,20,60), (25,62,85,125)]
    features=[]
    for diff in (abs(roi-baseline),abs(roi-np.roll(roi,3,axis=0)),abs(roi-np.roll(roi,9,axis=0))):
        for y1,y2,x1,x2 in regions:
            b=diff[:,y1:y2,x1:x2]
            features.append(np.minimum(b,30).mean(axis=(1,2)))
    # Mean intensity of a compact grid in the port area for assessing which side was visited.
    grid=roi[:,5:65,:].reshape(len(t),6,10,14,10).mean(axis=(2,4))
    np.savez(cache/f'{trial}_features.npz',t=t,features=np.stack(features,axis=1),grid=grid)
with ThreadPoolExecutor(max_workers=5) as pool:
    list(pool.map(extract,requests.trial))
