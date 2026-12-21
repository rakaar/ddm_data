# %% Only this scoring step opens the saved frame columns and the Harp binary.
from pathlib import Path
import numpy as np
import pandas as pd

here = Path(__file__).resolve().parent
out = here/'outputs'
session = Path('/mnt/disk2/ASD_rats_sleap_training/sleap_run/cntnap2/ASD0018/251201')
pred = pd.read_csv(out/'predictions.csv',float_precision='round_trip')
log = pd.read_csv(session/'out_ASD0018_251201.csv',float_precision='round_trip').sort_values('trial')
log['mt_end'] = log.mt_start+log.timed_mt
events = ['trial_start','cnp_start','rt_start','mt_start','mt_end']

# %% Verify the exported frame convention using the Rig's register map and existing
# camera sync procedure. Each timestamped U8 event is a 13-byte Harp message.
a = np.fromfile(session/'events/123006/behavior/behavior_32.bin',dtype='u1').reshape(-1,13)
assert (a[:,1]==11).all() and (a[:,2]==32).all() and (a[:,4]==17).all()
sec = a[:,5:9].copy().view('<u4').ravel()
ticks = a[:,9:11].copy().view('<u2').ravel()
bits = a[:,11]
fall = np.flatnonzero(np.diff(((bits&8)!=0).astype('i1'))==-1)+1
stamps = sec[fall].astype('f8')+ticks[fall]*.000032
cnp = ((bits[fall]&2)>0).astype('i1')
camera = pd.read_csv(session/'cam_metadata_123006.csv',header=None,names=['timestamp','id','gpio'])
si = np.flatnonzero(np.diff(cnp)==-1)+1
mi = np.flatnonzero(np.diff(camera.gpio)==-1)+1
offset = si[-1]-mi[-1]
print('Camera rows, pulse count, pulse offset, median ms/frame',len(camera),len(stamps),offset,np.median(np.diff(stamps))*1000)
assert offset>=0 and np.all(np.diff(stamps)>0) and offset+len(camera)<=len(stamps)
pulse = stamps[offset:offset+len(camera)]
for e in events:
    present = log[e+'_frame'].notna()
    assert present.equals(log[e].notna())
    gold = log.loc[present,e+'_frame'].to_numpy()
    regenerated = np.searchsorted(pulse,log.loc[present,e])+1
    print(e,'reproduced from pulses',sum(regenerated==gold),'/',len(gold))
    assert np.array_equal(regenerated,gold)
log['end_exclusive'] = np.searchsorted(pulse,log.trial_end,side='right')+1

# %% A predicted CNP must fall within the actual start/end interval and be closest to
# the correct logged CNP among ALL entries. Retain the two criteria separately.
ref = log.dropna(subset=['cnp_start_frame'])
assert set(pred.trial)==set(ref.trial) and len(pred)==len(ref)
b = pred.merge(log[['trial','success','abort_type','end_exclusive']+events+[e+'_frame' for e in events]],
               on='trial',validate='1:1').sort_values('draw')
idx = np.argmin(abs(b.cnp_start_pred.to_numpy()[:,None]-ref.cnp_start_frame.to_numpy()[None,:]),axis=1)
b['closest_harp_trial'] = ref.trial.to_numpy()[idx]
b['inside_trial'] = (b.cnp_start_pred>=b.trial_start_frame)&(b.cnp_start_pred<b.end_exclusive)
b['trial_match'] = (b.closest_harp_trial==b.trial)&b.inside_trial
b['edge_vs_harp_frames'] = b.entry_edge_frame-b.cnp_start_frame
for e in events:
    b[e+'_error_frames'] = b[e+'_pred']-b[e+'_frame']
    b[e+'_forward_error_frames'] = b[e+'_forward']-b[e+'_frame']
    ok = b[e+'_pred'].notna()
    ix = b.loc[ok,e+'_pred'].astype(int).to_numpy()-1
    hd = b.loc[ok,e+'_frame'].astype(int).to_numpy()-1
    b.loc[ok,e+'_error_ms'] = 1000*(pulse[ix]-pulse[hd])
    b.loc[ok,e+'_vs_event_ms'] = 1000*(pulse[ix]-b.loc[ok,e].to_numpy())
first = ['draw','fold','trial','success','abort_type','closest_harp_trial','inside_trial','trial_match',
         'cnp_start_pred','cnp_start_frame','cnp_start_error_frames','cnp_start_error_ms',
         'entry_edge_frame','edge_vs_harp_frames','entry_edge_residual_ms','pred_camera_s']
b = b[first+[col for col in b if col not in first]]
for col in b:
    if col.endswith(('_frame','_frames','_pred','_forward')):
        b[col] = b[col].astype('Int64')
summaries=[]
for label,part in [('random_100',b[b.fold==1]),('all_793',b)]:
    part.to_csv(out/(label+'.csv'),index=False,float_format='%.9f')
    print(label,'trial matches',part.trial_match.sum(), 'in trial',part.inside_trial.sum(),
          'wrong nearest',(part.closest_harp_trial!=part.trial).sum())
    for e in events:
        val = part[e+'_error_frames'].dropna()
        fw = part[e+'_forward_error_frames'].dropna()
        summaries.append(dict(sample=label,event=e,n=len(val),earlier=(val<0).sum(),exact=(val==0).sum(),
                              later=(val>0).sum(),within_one=(val.abs()<=1).sum(),max_abs_frames=val.abs().max(),
                              forward_exact=(fw==0).sum(),forward_within_one=(fw.abs()<=1).sum()))
    print('nearest CNP error',part.cnp_start_error_frames.value_counts().to_dict(),
          'forward CNP error',part.cnp_start_forward_error_frames.value_counts().to_dict())
    print('nearest GPIO minus HARP frame',part.edge_vs_harp_frames.value_counts().to_dict())
    print('CNP pulse minus event (ms)',part.cnp_start_vs_event_ms.describe().round(4).to_dict())
    print('over 25ms or more than one frame from HARP')
    print(part.loc[(part.entry_edge_residual_ms.abs()>25)|(part.cnp_start_error_frames.abs()>1),first].head(5).to_string(index=False))
summary = pd.DataFrame(summaries)
summary.to_csv(out/'summary.csv',index=False)
print(summary.to_string(index=False))
print(b[first].head(7).to_string(index=False))
