# %% Shared paths and native-pixel checks for MV93 S7. Use the existing DLC packages from the project interpreter.
from pathlib import Path
import os, sys
sys.path.insert(0, os.environ.get('MV93_DLC_PACKAGES','/home/rlab/miniforge3/envs/DEEPLABCUT/lib/python3.12/site-packages'))
import cv2
import numpy as np
import pandas as pd

cv2.setNumThreads(1)
out = Path(os.environ['MV93_RUN'])

def trials(split):
    d = pd.read_csv(out/'manifest.csv')
    if split=='pilot':
        d = d[d.split.isin(['prior','test'])].sort_values(['split','filename','trial'])
    elif split!='all':
        d = d[d.split==split]
    assert len(d),split
    return d

def clip_path(r):
    return out/'clips'/f'{r.trial}_{r.start}_{r.end}.mkv'

def read_clip(r):
    cap = cv2.VideoCapture(str(clip_path(r)),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    raw = []
    while True:
        ok, image = cap.read()
        if not ok:
            break
        raw.append(image[:,:,0].copy())
    cap.release()
    data = np.asarray(raw)
    if data.shape!=(r.n_frames,500,700):
        raise ValueError(f'Incomplete clip for {r.trial}: {data.shape}. Remove just this cached clip and fetch again.')
    return data
def stretch(frame):
    counts=np.bincount(frame.ravel(),minlength=256).cumsum()
    q=(frame.size-1)*np.array([.01,.995])
    left=np.floor(q).astype(int); frac=q-left
    a=counts.searchsorted(left,side='right').astype(float)
    c=counts.searchsorted(left+1,side='right').astype(float)
    lo,hi=np.where(frac<.5,a+(c-a)*frac,c-(c-a)*(1-frac))
    assert hi>lo
    lut=np.clip((np.arange(256,dtype=float)-lo)*255/(hi-lo),0,255).astype('uint8')
    return lut[frame],lo,hi
