# %% Select the LED7 S7 cohort. RT is an inclusion criterion, not a fixed clip duration.
from pathlib import Path
import gzip, json, os, shlex, subprocess
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
repo = here.parents[1]
out = Path(os.environ['MV93_RUN'])
out.mkdir(parents=True, exist_ok=True)
alignment = here.parent/'mv93_video_alignment'
seed = 20261223
raw = pd.read_csv(repo/'raw_data/LED7_s7.csv', low_memory=False)
d = raw[raw.animal.eq(93) & raw.session_type.eq(7) & raw.training_level.eq(16)
        & raw.repeat_trial.fillna(0).isin([0, 2]) & raw.LED_trial.fillna(0).eq(0)
        & raw.success.isin([1, -1]) & raw.response_poke.isin([2, 3])
        & (raw.timed_fix - raw.intended_fix).between(0, .6)].copy()
d['csv_rt_ms'] = (d.timed_fix - d.intended_fix)*1000
m = pd.read_csv(alignment/'outputs/s7_trial_video_map.csv')
keys = ['session','trial']
d = d[keys+['csv_rt_ms','success','response_poke','LED_trial']].merge(
    m.drop(columns=['success','response_poke','LED_trial']), on=keys, how='left', validate='1:1')
assert len(d)==8508 and d.eligible.sum()==8424 and (d.csv_rt_ms-d.rt_ms).abs().max()<.001
assert (d.response_poke.map({2:'left',3:'right'})==d.choice).all()
d[keys] = d[keys].astype(int)
d['rt_ms'] = d.pop('csv_rt_ms')
d[~d.eligible].to_csv(out/'excluded.csv', index=False)
d = d[d.eligible].copy()
assert d.filename.str.startswith('video_MV93_').all()
inventory = pd.read_csv(alignment/'inputs/Ganon_MV93_Setup3_inventory.csv')
d = d.merge(inventory[['filename','video_frames','avi_playback_fps']], how='left', on='filename', validate='m:1')
assert d.video_frames.notna().all() and (d.avi_playback_fps==100).all()
prior = pd.read_csv(alignment/'outputs/s7_check_100.csv').trial
d['split'] = np.where(d.trial.isin(prior), 'prior', 'rest')
new = np.random.default_rng(seed).choice(np.sort(d.loc[d.split=='rest','trial']),size=100,replace=False)
d.loc[d.trial.isin(new),'split'] = 'test'
assert d.split.eq('prior').sum()==63

# %% Save exact frame times for all mapped trials, including any camera gaps.
fields = ['trial','camera_csv','video_frames','camera_sound_s','clock_slope','rt_ms','scheduled_sound_nearest_frame']
cache = out/'camera.jsonl.gz'
if not cache.exists():
    ssh = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes']
    if os.getenv('MV93_SOCKET'):
        ssh += ['-S',os.environ['MV93_SOCKET']]
    cmd = 'OPENBLAS_NUM_THREADS=1 /home/rlab/raghavendra/ddm_data/.venv/bin/python -c '+shlex.quote((here/'camera.py').read_text())
    data = subprocess.check_output(ssh+['rlab@ganon',cmd],input=json.dumps(d[fields].to_dict('records')).encode())
    assert len(gzip.decompress(data).splitlines())==len(d)
    cache.write_bytes(data)
with gzip.open(cache,'rt') as f:
    meta = {r['trial']:r for r in map(json.loads,f)}
assert set(meta)==set(d.trial)
summaries = []
for r in d.itertuples():
    h = meta[r.trial]
    ms = np.array(h['time_ms'])
    assert h['start']+np.argmin(abs(ms))==r.scheduled_sound_nearest_frame
    assert min(ms)>=-100.0001 and max(ms)<=r.rt_ms+100.0001
    gaps = (np.diff(h['counter'])!=1) | (np.diff(ms)>13)
    summaries.append(dict(trial=r.trial,start=h['start'],end=h['end'],n_frames=len(ms),
                          gaps=int(gaps.sum()),edge_gap=h['gap_left'] or h['gap_right'],
                          camera_extra_rows=h['camera_extra_rows'],outside_trial=h['start']<r.first_frame or h['end']-1>r.last_frame))
d = d.merge(pd.DataFrame(summaries),on='trial',validate='1:1').sort_values(['filename','trial'])
d.to_csv(out/'manifest.csv',index=False)
print(d.groupby('split').agg(trials=('trial','size'),sessions=('session','nunique'),frames=('n_frames','sum'),
                              gaps=('gaps','sum'),edge_gaps=('edge_gap','sum'),outside=('outside_trial','sum')))
print('Mapped',len(d),'frames',d.n_frames.sum(),'sessions',d.session.nunique())
