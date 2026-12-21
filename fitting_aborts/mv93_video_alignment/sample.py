# %% Draw the sample once, before reading any image. Re-run the raw-data audit first.
import numpy as np
import pandas as pd
from audit import d, align, meta, outdir

# %% Parameters
SEED = 20261221
N_TEST = 100
CALIBRATION_PER_VIDEO = 12

# %% S7 responses. Include both correct and error trials, repeats and both LED states.
s7 = d.loc[d.session_type.eq(7)].sort_values('trial').copy()
s7['rt_ms'] = 1000*(s7.timed_fix - s7.intended_fix)
s7['choice'] = s7.response_poke.map({2:'left', 3:'right'})
eligible = s7.loc[s7.full_window_mv93 & s7.choice.notna() & s7.rt_ms.notna()].copy()
rng = np.random.default_rng(SEED)
test = rng.choice(eligible.index, size=N_TEST, replace=False)
cal = np.concatenate([rng.choice(group.index, size=CALIBRATION_PER_VIDEO, replace=False)
                      for _, group in eligible.drop(test).groupby('filename')])
sample = eligible.loc[np.r_[test,cal]].copy()
sample['split'] = np.where(sample.index.isin(test), 'test', 'calibration')
sample['draw'] = np.arange(1,len(sample)+1)
cols = ['draw','split','session','date','trial','filename','LED_trial','success','intended_fix',
        'rt_ms','choice','response_poke','timed_RT','counter_gap_in_trial']
sample[cols].to_csv(outdir/'reference.csv',index=False)
sample.loc[sample.split.eq('calibration'),['trial','rt_ms','choice']].to_csv(outdir/'calibration.csv',index=False)
print('Mapped / choice eligible / evaluation / calibration',len(s7),len(eligible),len(test),len(cal))

# %% Refit each clock without any of the 100 test entry times. Position fixed clips at
# scheduled sound onset only. No withdrawal times, trial ends, or choices go to the reader.
d.loc[test,'rel'] = np.nan
clock = []
for f,group in sample.groupby('filename'):
    x,y,sel,err,slope,offset,k = align(f,meta[f])
    residual = y[sel] - (x*slope+offset)
    used = abs(residual)<=0.025
    assert used.sum()>50 and np.all(np.diff(sel[used])>0)
    zero = (group.rel + group.intended_fix - offset)/slope
    sample.loc[group.index,'camera_sound_s'] = zero
    sample.loc[group.index,'slope'] = slope
    clock.append([f,meta[f]['meta'],slope,offset,int(used.sum()),np.median(abs(residual[used]))*1000])
pd.DataFrame(clock,columns=['filename','camera_csv','slope','offset_s','matched','median_error_ms']).to_csv(
    outdir/'validation_clocks.csv',index=False)
assert np.isfinite(sample.camera_sound_s).all()
sample['camera_csv']=sample.filename.map(lambda f: meta[f]['meta'])
sample[['draw','split','trial','filename','camera_csv','camera_sound_s','slope']].to_csv(
    outdir/'clip_requests.csv',index=False)
