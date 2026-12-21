# %% Check held-out entries against every transition, including missing events.
from pathlib import Path
import numpy as np
import pandas as pd
import json

here = Path(__file__).resolve().parent
out = here/'outputs'
edges = {m['file']:np.array(m['edges0'][1:]) for m in map(json.loads,(here/'inputs/camera.jsonl').read_text().splitlines()) if 'edges0' in m}
b = pd.read_csv(out/'s7_check_100.csv',float_precision='round_trip')
clocks = pd.read_csv(out/'validation_clocks.csv').set_index('filename')
m = pd.read_csv(out/'s7_trial_video_map.csv').set_index('trial')
rows=[]
for r in b.itertuples():
    # The request origin is entry + intended fixation. Recover the test entry time
    # without using the withdrawal estimate, response, or full-map clock.
    x = edges[r.filename]
    cnp = r.camera_sound_s-r.intended_fix/r.slope
    k = abs(x[:,1]-cnp).argmin()
    delay = 1000*(cnp-x[k,1])*r.slope
    rows.append([r.draw,r.trial,r.filename,cnp,cnp*r.slope+clocks.loc[r.filename,'offset_s'],
                 int(x[k,0]),x[k,1],delay,abs(delay)<=25])
e = pd.DataFrame(rows,columns=['draw','trial','filename','expected_entry_camera_s',
                             'entry_session_s','nearest_edge_frame','nearest_edge_camera_s',
                             'entry_minus_edge_ms','within_25ms'])
assert not e[e.within_25ms].duplicated(['filename','nearest_edge_frame']).any()
e.to_csv(out/'heldout_entries.csv',index=False)
print(e.iloc[0])
print(e[~e.within_25ms].to_string(index=False))
print(e.loc[e.within_25ms,'entry_minus_edge_ms'].abs().describe())
print(e.merge(b[['trial','abs_error_ms']],on='trial').query('abs_error_ms>50').entry_minus_edge_ms.abs().describe())
print('Test draws from files with unequal counts',b.loc[b.camera_rows_minus_avi_frames!=0].abs_error_ms.describe())
print('events before trial end',sum(b.withdrawal_frame_after<=m.loc[b.trial,'last_frame'].to_numpy()))
print('entry example')
trial=e.trial.iloc[0]
f=e.filename.iloc[0]
c=clocks.loc[f]
print(c.to_string())
print(m.loc[trial,['start_rel_s','time_to_CNP','intended_fix','timed_fix']].to_string())
print('first example and neighboring edges')
for _,r in m.query('trial>=21018 and trial<=21022').iterrows():
    te=r.start_rel_s+r.time_to_CNP
    idx=abs(edges[f][:,1]*c.slope+c.offset_s-te).argmin()
    print(r.name,te,edges[f][idx,:2],te-(edges[f][idx,1]*c.slope+c.offset_s))
