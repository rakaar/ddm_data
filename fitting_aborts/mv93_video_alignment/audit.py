# %% Read the saved camera event inventory and the full MATLAB behavior table.
from io import BytesIO
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.io.matlab._mio5 import MatFile5Reader
from scipy.spatial import cKDTree

root = Path(__file__).resolve().parent / 'inputs'
meta = {r['file']:r for r in map(json.loads,(root/'camera.jsonl').read_text().splitlines())}
v = pd.read_csv(root/'Ganon_MV93_Setup3_inventory.csv').query("session_type_on_date!='S1'").set_index("filename")

# %% The MATLAB table data and names are in MCOS cells 9 and 14 in this export.
raw=loadmat('raw_data/outMatrix_LED7_latest.mat')['__function_workspace__'].tobytes()
stream=BytesIO(b'MATLAB 5.0 MAT-file'.ljust(116,b' ')+b'\0'*8+raw[:4]+raw[8:])
reader=MatFile5Reader(stream);reader.initialize_read();reader.read_file_header();header,_=reader.read_var_header()
cells=list(reader.read_var_array(header)['MCOS'][0,0][0]['arr'].flat)
d=pd.DataFrame({k.item():a.ravel() for k,a in zip(cells[14].flat,cells[9].flat)})
d=d[(d.animal==93)&d.session_type.isin([7,8,9])].copy().reset_index(drop=True)

for col in ['session','session_type','trial']: d[col]=d[col].astype(int)
for col in ['trial_start','trial_end']: d[col]=(d[col]-719529)*86400

d['cnp']=d.trial_start+d.time_to_CNP
d['t0']=d.groupby('session').trial_start.transform('min')
d['rel']=d.cnp-d.t0

# %% Match irregular center-port intervals across clocks.
def align(f,r):
 b=d[d.session==v.loc[f,'session_on_date']]
 y=b.rel.dropna().values
 x=np.array(r['edges0'])[1:,1]
 if len(x)<5:return None
 # Match runs of 4 nearly identical inter-entry intervals
 dx=np.lib.stride_tricks.sliding_window_view(np.diff(x),4)
 dy=np.lib.stride_tricks.sliding_window_view(np.diff(y),4)
 a,j=cKDTree(dy).query(dx,p=np.inf)
 keep=a<.04
 if keep.sum()<2:
  return None
 idx=np.where(keep)[0]
 k=np.unique(np.array([(i+h,j[i]+h) for i in idx for h in range(5)]),axis=0)
 xx=x[k[:,0]]; yy=y[k[:,1]]
 slope,off=np.polyfit(xx,yy,1)
 for th in [0.2,.06,.025]:
  z=x*slope+off
  sel=np.abs(z[:,None]-y[None,:]).argmin(axis=1)
  err=(y[sel]-z)
  good=np.abs(err)<th
  if good.sum()<4:break
  slope,off=np.polyfit(x[good],y[sel[good]],1)
 return x,y,sel,err,slope,off,k

# %% Include every S7/S8/S9 row from the full behavioral table, including timeouts.
outdir=Path(__file__).resolve().parent / 'outputs'
outdir.mkdir(exist_ok=True)
standard=pd.concat([pd.read_csv('raw_data/LED7_s%d.csv'%i,usecols=['animal','trial','session','session_type']).query('animal==93') for i in [7,8,9]])
keys=['session_type','session','trial']
d['in_standard_csv']=pd.MultiIndex.from_frame(d[keys]).isin(pd.MultiIndex.from_frame(standard[keys]))
assert d.in_standard_csv.sum()==len(standard)==49081 and len(d)==49315
d['date']=pd.to_datetime(d.t0,unit='s').dt.strftime('%Y-%m-%d')
d['start_rel_s']=d.trial_start-d.t0
d['end_rel_s']=d.trial_end-d.t0
d['filename']=''
d['status']='no AVI for session date'
d['full_window_mv93']=False
d['full_window_with_candidate']=False
d['has_CNP_time']=d.cnp.notna()
d['CNP_in_window']=False
d['CNP_edge_error_ms']=np.nan
d['counter_gap_in_trial']=False
d['largest_gap_ms']=np.nan
d['camera_start_elapsed_s']=np.nan
d['camera_end_elapsed_s']=np.nan

# %% Retain the MV90 filename. Test it separately from the named MV93 recordings.
candidate='video_MV90_2024-08-22T11_01_07.avi'
v.loc[candidate,'session_on_date']=45
v.loc[candidate,'video_frames']=745027
meta[candidate]=next(r for r in map(json.loads,(root/'extra.jsonl').read_text().splitlines()) if '2024-08-22T11_01_07' in r['file'])
# These two interrupted AVI files have incomplete indexes. Counts are from ffprobe -count_packets.
packets={'video_MV93_2024-10-21T11_36_03.avi':631177,'video_MV93_2024-10-28T13_17_03.avi':506845}
records=[]
for f,r in sorted(meta.items()):
 session=int(v.loc[f,'session_on_date'])
 ix=d.index[d.session==session]
 b=d.loc[ix]
 is_candidate=f==candidate
 name=('/mnt/disk1/Rat_Videos/sleap/videos/setup3/'+f)
 info=dict(session_type=int(b.session_type.iloc[0]),session=session,date=b.date.iloc[0],filename=f,ganon_path=name,alternate_animal_label=is_candidate,
           camera_csv=r.get('meta',f.replace('video_MV93_','cam_metadata_').replace('.avi','.csv')),avi_frames_or_packets=packets.get(f,int(v.loc[f,'video_frames'])),counter_source='packet count' if f in packets else ('decoded count' if '11_28_59' in f else 'AVI header'),
           camera_rows=r.get('rows'),camera_span_s=r.get('span'),camera_transitions=r.get('changes0'),synchronised=False)
 records.append(info)
 if f=='video_MV93_2024-11-15T11_35_40.avi':
  # First frame counters 571428747 and 571434073 differ by 5326 frames.
  # At ~100 Hz this uniquely resolves the 128 s camera clock wrap.
  nextfile='video_MV93_2024-11-15T11_36_33.avi'
  *_,slope,off,k=align(nextfile,meta[nextfile])
  c1,c2=418953589,2205242934
  delta=((c2>>25)+((c2>>12)&8191)/8000 - ((c1>>25)+((c1>>12)&8191)/8000)) % 128
  assert abs(delta-5326/100)<0.1
  off-=delta*slope
  stop=off+slope*r['span']
  info.update(synchronised=True,matches_25ms=0,clock_slope=slope,camera_zero_from_session_start_s=off,usable_stop_from_session_start_s=stop,
              note='Camera clock linked to second Nov 15 clip by continuous counter and 53.24125 s separation between first frames.')
 elif 'error' in r or r['changes0']==0:
  info['note']='No usable center-port timing pattern. Excluded from aligned windows.'+(' Truncated last metadata row.' if 'error' in r else '')
  if session==103: d.loc[ix,'status']='only short clips without synchronization'
  continue
 else:
  x,y,sel,err,slope,off,k=align(f,r)
  # Check the final linear fit against center-port events. No imaging of the animal is needed for this.
  aligned=x*slope+off
  residual=y[sel]-aligned
  accepted=np.abs(residual)<=0.025
  assert np.all(np.diff(sel[accepted])>0),f
  stop=off+slope*r['span']
  if info['avi_frames_or_packets']<r['rows']:
   stop-=slope*(r['rows']-info['avi_frames_or_packets'])*r['med']
  info.update(synchronised=True,matches_25ms=int(accepted.sum()),median_absolute_error_ms=round(np.median(np.abs(residual[accepted]))*1000,3),
             p95_absolute_error_ms=round(np.percentile(np.abs(residual[accepted]),95)*1000,3),clock_slope=slope,
              camera_zero_from_session_start_s=off,usable_stop_from_session_start_s=stop,
              note=('MV90 filename, strong MV93 timing match. Counted only in the alternative estimate.' if is_candidate else
                    'Interrupted AVI. Window capped by camera timestamps and available packet count.' if f in packets else ''))
 # Missing trial starts cannot establish complete intervals.
 start=b.start_rel_s.to_numpy()
 end=b.end_rel_s.to_numpy()
 full=(start>=off)&(end<=stop)
 partial=(start<stop)&(end>off)&~full
 if f in packets and session==69:
  # File ends within one packet-count discrepancy of the last trial boundary.
  partial|=(b.trial.to_numpy()==45696)
  full&=~partial
 cnp=b.rel.to_numpy()
 cnp_in=(cnp>=off)&(cnp<=stop)
 d.loc[ix[cnp_in],'CNP_in_window']=True
 if r['changes0']:
  hit_ix=ix[b.rel.notna()][sel[accepted]]
  d.loc[hit_ix,'CNP_edge_error_ms']=residual[accepted]*1000
 for u,w in [('partial',partial),('full',full)]:
  if not w.any():continue
  assert not d.loc[ix[w],'full_window_with_candidate'].any()
  d.loc[ix[w],'filename']=f
  d.loc[ix[w],'camera_start_elapsed_s']=(start[w]-off)/slope
  d.loc[ix[w],'camera_end_elapsed_s']=(end[w]-off)/slope
  d.loc[ix[w],'status']=('candidate MV90 full window' if is_candidate else 'full window') if u=='full' else 'partial window'
 if not is_candidate:d.loc[ix[full],'full_window_mv93']=True
 d.loc[ix[full],'full_window_with_candidate']=True
 info['complete_trial_windows']=int(full.sum())
 info['partial_trial_windows']=int(partial.sum())
 for index,a,z,step in r['gaps']:
  if step<=1:continue
  hit=(start<off+z*slope)&(end>off+a*slope)
  if hit.any():
   d.loc[ix[hit],'counter_gap_in_trial']=True
   d.loc[ix[hit],'largest_gap_ms']=np.fmax(d.loc[ix[hit],'largest_gap_ms'].values,(z-a)*1000)

# %% Report separately the evidence for trial windows and frame continuity.
d.loc[(d.status=='no AVI for session date')&d.session.isin(v.session_on_date),'status']='outside synchronized windows'

d.loc[d.trial==45696,'status']='uncertain at truncated AVI end'
d['matched_CNP_25ms']=d.CNP_edge_error_ms.notna()
d['CNP_in_window_named']=d['CNP_in_window'] & (d.filename!=candidate)
d['candidate_only']=d['full_window_with_candidate']&~d['full_window_mv93']
d['full_no_counter_gap']=d.full_window_mv93&~d.counter_gap_in_trial
d['trial_start_time']=pd.to_datetime(d.trial_start,unit='s').dt.round('ms')
d['trial_end_time']=pd.to_datetime(d.trial_end,unit='s').dt.round('ms')
d['full_with_CNP']=d.full_window_mv93&d.has_CNP_time
d['full_with_CNP_alt']=d.full_window_with_candidate&d.has_CNP_time
d['full_standard_csv']=d.full_window_mv93&d.in_standard_csv
d['full_standard_csv_alt']=d.full_window_with_candidate&d.in_standard_csv
counts={'trials':('trial','size'),'full_named':('full_window_mv93','sum'),'full_with_candidate':('full_window_with_candidate','sum'),
        'full_named_no_counter_gap':('full_no_counter_gap','sum'),'trials_with_CNP':('has_CNP_time','sum'),'full_named_with_CNP':('full_with_CNP','sum'),
        'full_alt_with_CNP':('full_with_CNP_alt','sum'),'CNP_in_window_named':('CNP_in_window_named','sum'),'CNP_in_window_alt':('CNP_in_window','sum'),'matched_CNP_alt':('matched_CNP_25ms','sum'),
        'standard_csv_trials':('in_standard_csv','sum'),'standard_csv_full_named':('full_standard_csv','sum'),'standard_csv_full_alt':('full_standard_csv_alt','sum')}
sessions=d.groupby(['session_type','session','date']).agg(**counts).reset_index()
summary=d.groupby('session_type').agg(**counts).reset_index()
for table in (sessions,summary):
 table['unconfirmed_named']=table.trials-table.full_named
 table['unconfirmed_with_candidate']=table.trials-table.full_with_candidate
 table['pct_full_named']=100*table.full_named/table.trials
 table['pct_full_with_candidate']=100*table.full_with_candidate/table.trials
fields=['animal','session_type','session','date','trial','success','abort_event','in_standard_csv','trial_start_time','trial_end_time','time_to_CNP','has_CNP_time','status','full_window_mv93','full_window_with_candidate','CNP_in_window_named','CNP_in_window','matched_CNP_25ms','CNP_edge_error_ms','counter_gap_in_trial','largest_gap_ms','filename','camera_start_elapsed_s','camera_end_elapsed_s']
d[fields].to_csv(outdir/'trial_coverage.csv',index=False,float_format='%.6f')
d.loc[~d.full_window_mv93,fields].to_csv(outdir/'trials_to_review.csv',index=False,float_format='%.6f')
sessions.to_csv(outdir/'sessions.csv',index=False,float_format='%.4f')
summary.to_csv(outdir/'summary.csv',index=False,float_format='%.4f')
videos=pd.DataFrame(records).sort_values(['session','filename'])
videos.to_csv(outdir/'video_alignment.csv',index=False,float_format='%.10f')
print(summary.round(3).to_string(index=False))
print(sessions.loc[sessions.unconfirmed_named>0,['session_type','session','date','trials','full_named','full_with_candidate','unconfirmed_named','unconfirmed_with_candidate','trials_with_CNP','CNP_in_window_alt']].to_string(index=False))
print('all sessions complete',sessions[sessions.unconfirmed_named==0].groupby('session_type').size().to_dict())
print(d.groupby(['session_type','status']).size())
print(videos.synchronised.sum(),videos.matches_25ms.min(),videos.p95_absolute_error_ms.max())
print('ALL',len(d),d.full_window_mv93.sum(),d.full_window_with_candidate.sum())
print(d[~d.full_window_with_candidate].groupby(['session','status']).trial.agg(['min','max','size']))
