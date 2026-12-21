# %% Fit on separate trials. The 100 behavioral answers are opened only by score.py.
import json, os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier

# %% Parameters chosen using only calibration clips, including four-fold checks there.
out = Path(__file__).resolve().parent/'outputs'
cache = Path(os.environ.get('MV93_CACHE','/tmp/mv93_s7_clips'))
regional_lags = np.array([-10,-6,-3,0,3,6,10,16,24])
port_lags = np.array([-4,0,4,12,24])
side_windows = [(.12,.22),(.22,.35),(.35,.52),(.52,.75)]
requests = pd.read_csv(out/'clip_requests.csv')
cal = pd.read_csv(out/'calibration.csv').set_index('trial')
test = requests.loc[requests.split.eq('test')]
assert len(test)==100 and len(cal)==348 and set(test.trial).isdisjoint(cal.index)

# %% Each column is derived solely from grayscale images at fixed relative frame offsets.
def features(trial):
    data = np.load(cache/f'{trial}_features.npz')
    t = data['t']
    port = np.load(cache/f'{trial}_port.npy')
    idx = np.flatnonzero((t>=0)&(t<=3))
    fine = port[np.clip(idx[:,None]+port_lags,9,len(t)-1)]
    broad = data['features'][np.clip(idx[:,None]+regional_lags,9,len(t)-1)]
    x = np.concatenate([fine.reshape(len(idx),-1),broad.reshape(len(idx),-1)],axis=1)
    return t,idx,x,data['grid']

def side_features(grid,t,rt):
    return np.concatenate([grid[(t>rt+lo)&(t<rt+hi)].mean(0).ravel() for lo,hi in side_windows])

# %% Teach a before/after classifier the appearance of center withdrawal.
# Denser sampling near the calibration event. Never use absolute time as a feature.
train_x,train_y,side_x = [],[],[]
for trial, row in cal.iterrows():
    t,idx,x,grid = features(trial)
    delta = t[idx]-row.rt_ms/1000
    j = np.arange(len(idx))
    keep = (abs(delta)<.12) | ((abs(delta)<.45)&(j%3==0)) | (j%18==0)
    train_x.append(x[keep])
    train_y.append(delta[keep]>=0)
    side_x.append(side_features(grid,t,row.rt_ms/1000))
motion = ExtraTreesClassifier(n_estimators=64,n_jobs=6,min_samples_leaf=3,random_state=0)
motion.fit(np.vstack(train_x),np.hstack(train_y))
side = ExtraTreesClassifier(n_estimators=150,n_jobs=4,random_state=0)
side.fit(np.stack(side_x),cal.choice)

# %% Choose the split that minimizes summed before/after disagreement. Place the event
# halfway between adjacent frames. Never use test RT to center the side classifier.
predictions=[]
for trial in test.trial:
    t,idx,x,grid = features(trial)
    p = motion.predict_proba(x)[:,1]
    j = np.argmin(np.cumsum(2*p-1))
    i = idx[j]
    rt = (t[i]+t[i+1])/2
    assert rt+.75<t[-1]
    prob = side.predict_proba(side_features(grid,t,rt)[None])[0]
    rec = json.loads((cache/f'{trial}.json').read_text())
    assert rec['streams']==['video']
    start = rec['start']
    predictions.append(dict(trial=trial,video_rt_ms=rt*1000,video_choice=side.classes_[np.argmax(prob)],
        right_vote_fraction=prob[1],clip_first_frame=start,clip_last_frame=rec['stop']-1,
        sound_nearest_frame=start+abs(t).argmin(),withdrawal_frame_before=start+i,
        withdrawal_frame_after=start+i+1,frame_step_ms=1000*(t[i+1]-t[i]),
        avi_fps=rec['fps'],camera_rows_minus_avi_frames=rec['n_camera']-rec['n_frames']))
pd.DataFrame(predictions).to_csv(out/'predictions.csv',index=False)
