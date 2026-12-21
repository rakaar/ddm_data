# %% Rebuild the S7 map from the complete log and all usable timing edges.
import os, shlex, subprocess
from io import StringIO
from pathlib import Path
import pandas as pd
from audit import d, videos, fields, outdir
here = Path(__file__).resolve().parent
ssh = ['ssh','-o','BatchMode=yes','-o','StrictHostKeyChecking=yes']
if 'MV93_SOCKET' in os.environ:
    ssh += ['-S',os.environ['MV93_SOCKET']]
remote_python = '/home/rlab/raghavendra/ddm_data/.venv/bin/python'

# %% Include deadlines and aborts in the map. Only define a comparison RT on choice trials.
table = d.loc[d.session_type.eq(7)].sort_values('trial').copy()
table['choice'] = table.response_poke.map({2:'left',3:'right'})
table['rt_ms'] = (1000*(table.timed_fix - table.intended_fix)).where(table.choice.notna())
table['eligible'] = table.full_window_mv93 & table.choice.notna() & table.rt_ms.notna()
assert table.trial.is_unique and table.full_window_with_candidate.all()
table = table.merge(videos[['filename','camera_csv','avi_frames_or_packets','clock_slope',
                            'camera_zero_from_session_start_s','ganon_path']],on='filename',validate='m:1')
table['camera_cnp_s'] = (table.rel-table.camera_zero_from_session_start_s)/table.clock_slope
table['camera_sound_s'] = (table.camera_cnp_s+table.intended_fix/table.clock_slope).where(table.rt_ms.notna())

# %% Only interval endpoints and camera event times are sent to the frame lookup.
request = table[['trial','camera_csv','avi_frames_or_packets','camera_start_elapsed_s',
                 'camera_end_elapsed_s','camera_cnp_s','camera_sound_s']]
code=(here/'read_indices.py').read_text()
result = subprocess.run(ssh+['rlab@ganon','OPENBLAS_NUM_THREADS=1 '+remote_python+' -c '+shlex.quote(code)],
                        input=request.to_csv(index=False),text=True,check=True,capture_output=True)
indices = pd.read_csv(StringIO(result.stdout),dtype='Int64')
table=table.merge(indices,on='trial',validate='1:1')
assert len(table)==17649 and table.eligible.sum()==13129
extra=['ganon_path','camera_csv','clock_slope','camera_zero_from_session_start_s',
       'start_rel_s','end_rel_s','camera_cnp_s','camera_sound_s','intended_fix','timed_fix',
       'LED_trial','response_poke','choice','rt_ms','eligible','candidate_only']
table[fields+extra+list(indices.columns[1:])].to_csv(outdir/'s7_trial_video_map.csv',index=False,float_format='%.10g')
