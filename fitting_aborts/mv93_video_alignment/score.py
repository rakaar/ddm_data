# %% Compare fixed image predictions with the previously withheld responses.
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

out=Path(__file__).resolve().parent/'outputs'
pred=pd.read_csv(out/'predictions.csv')
ref=pd.read_csv(out/'reference.csv').query("split=='test'").copy()
q=pd.read_csv(out/'clip_requests.csv').query("split=='test'")
b=ref.merge(pred,on='trial',validate='1:1').merge(q,on=['trial','filename','split','draw'],validate='1:1')
b=b.sort_values('draw').reset_index(drop=True)
assert len(b)==len(ref)==len(pred)==100 and b[['video_rt_ms','rt_ms','video_choice','choice']].notna().all().all()
b['error_ms']=b.video_rt_ms-b.rt_ms
b['abs_error_ms']=b.error_ms.abs()
b['choice_match']=b.choice==b.video_choice
b['both_within_50ms']=b.choice_match & (b.abs_error_ms<=50)
cols=['draw','trial','date','session','filename','rt_ms','video_rt_ms','error_ms','abs_error_ms',
      'choice','video_choice','choice_match','both_within_50ms']
b[cols+[c for c in b if c not in cols]].to_csv(out/'s7_check_100.csv',index=False,float_format='%.10g')
print(b.iloc[0].to_string())
print('by LED, success',pd.crosstab(b.LED_trial,b.success))
print('choice',pd.crosstab(b.choice,b.video_choice))
print(b[['rt_ms','video_rt_ms','abs_error_ms','error_ms']].describe(percentiles=[.5,.75,.9,.95,.99]))
print('rho, r',spearmanr(b.rt_ms,b.video_rt_ms).statistic,pearsonr(b.rt_ms,b.video_rt_ms).statistic)
for h in [10,20,25,50,100]:
    print('within ms / both',h,(b.abs_error_ms<=h).sum(),((b.abs_error_ms<=h)&b.choice_match).sum())
print('over 50ms or choice mismatch')
print(b.loc[(b.abs_error_ms>50)|~b.choice_match,cols[:-1]+['right_vote_fraction','counter_gap_in_trial','camera_rows_minus_avi_frames']].round(2).to_string(index=False))
print('files with unequal counts',b.groupby('filename').camera_rows_minus_avi_frames.first().value_counts())
print('gap in whole test window',b.counter_gap_in_trial.sum())
print('AVI frame rates',b.avi_fps.value_counts())
print('step',b.frame_step_ms.describe())
print('max gap in ref', b.counter_gap_in_trial.value_counts())
# %% Negative control. For each draw, compare the video to every OTHER tested trial
# in the same file. Average within that draw first so large groups don't dominate.
pairs=b.merge(b[['filename','trial','rt_ms','choice']],on='filename',suffixes=['','_other'])
pairs=pairs.loc[pairs.trial!=pairs.trial_other].copy()
pairs['wrong_choice_match']=pairs.choice_other==pairs.video_choice
pairs['wrong_within_50ms']=abs(pairs.video_rt_ms-pairs.rt_ms_other)<=50
pairs['wrong_both']=pairs.wrong_choice_match & pairs.wrong_within_50ms
pairs['within_50ms']=pairs.abs_error_ms<=50
control=pairs.groupby('draw')[['choice_match','within_50ms','both_within_50ms','wrong_choice_match','wrong_within_50ms','wrong_both']].mean()
control.to_csv(out/'same_file_control.csv')
print('pairs and draws',len(pairs),len(control),pairs.filename.nunique(),control.mean())
