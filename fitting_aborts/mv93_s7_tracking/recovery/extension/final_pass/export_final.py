# %% Keep all prior measurements. Separate movement near the center, outer markers, zoomed features and interrupted tracks.
from cohort import *
import shutil

idx=pd.read_csv(base/'trial_index.csv').set_index('trial')
idx['prior_tier']=idx.tier
target=idx.tier.eq('unresolved')
keys=['trial','part']
all_segments=[]
parts=[]
audit=[]
for prefix in ('','additional_'):
    seg=pd.read_csv(dest/(prefix+'segments.csv'))
    all_segments.append(seg)
    refs=seg[seg.complete].copy()
    a=pd.read_csv(dest/(prefix+'segment_coordinates.csv.gz'))
    parts.append(a.merge(refs[keys+['method']],on=keys,validate='m:1'))
    audit.append(refs)
    for method in ('rotation','withdrawal','local'):
        if prefix and method=='withdrawal':continue
        d=pd.read_csv(dest/(prefix+method+'.csv'))
        if method=='withdrawal':d['part']=0
        z=d[d.status=='passed'].copy()
        z['method']=method
        audit.append(z)
        parts.append(pd.read_csv(dest/(prefix+method+'_coordinates.csv.gz')).assign(method=method))

allq=pd.concat(audit,ignore_index=True)
allp=pd.concat(parts,ignore_index=True)
# Precedence follows the analysis order. Every method uses a complete track of the same feature.
q=allq.drop_duplicates(keys,keep='first').copy()
p=allp.merge(q[keys+['method']],on=keys+['method'],validate='m:1')
cross=allp.merge(p[keys+['k','method','dx','dy']],on=keys+['k'],suffixes=['','_chosen'],validate='m:1')
cross=cross[cross.method!=cross.method_chosen]
cross['delta']=np.hypot(cross.dx-cross.dx_chosen,cross.dy-cross.dy_chosen)
q=q.join(cross.groupby(keys).delta.max().rename('cross_delta'),on=keys)
q['max_comparison']=q[['cross_delta','alternative_max']].max(axis=1)
q['marker_flag']=q.max_comparison.gt(4)
q['session']=q.trial.map(idx.session)
q.to_csv(dest/'selected_checks.csv',index=False)
old=pd.read_csv(base/'movement_paths.csv.gz')
controls=p[(p.part==0)&~p.trial.isin(idx.index[target])].copy()
controls['frame0']=controls.trial.map(idx.reference_frame0)+controls.k
controls=controls.merge(old,on=['trial','frame0'],validate='1:1',suffixes=['','_old'])
controls['error']=np.hypot(controls.dx-controls.dx_from_reference,controls.dy-controls.dy_from_reference)
check=s[s.group!='target'][['group','session','role']].join(controls.groupby('trial').error.max().rename('max_difference_px'))
check=check.join(q[q.part==0].set_index('trial').method)
check.to_csv(dest/'control_trials.csv')
print(check.groupby('group').max_difference_px.agg(['count','median',lambda x:x.quantile(.95),'max']))
print('additional methods',q[q.trial.isin(idx.index[target])].groupby(['part','method']).size(),flush=True)
# %% Actual time stamps and accepted motion from center-region features.
cols=['trial','frame0','sound_ms','exit_ms','reference','dlc_hp-c_score','dlc_hp-c_x','dlc_hp-c_y','counter']
time=pd.read_csv(out/'all/frames.csv.gz',usecols=cols)
time=time[time.frame0.between(time.trial.map(idx.reference_frame0),time.trial.map(idx.exit_last_frame0))].copy()
time['k']=time.frame0-time.trial.map(idx.reference_frame0)
for k in ['session','choice','rt_ms','rt_band']:
    time[k]=time.trial.map(idx[k])
p=p.merge(time,on=['trial','k'],validate='m:1')
center=p[(p.part==0)&p.trial.isin(idx.index[target])].copy()
new=q[(q.part==0)&q.trial.isin(idx.index[target])].set_index('trial')
assert len(new)==130
idx.loc[new.index,'tier']='motion_only'
idx.loc[new.index,'method']='final_'+new.method
idx.loc[new.index,'has_motion']=True
idx.loc[new.index,'no_center_check']=True
idx.loc[new.index,'two_method_delta']=new.max_comparison
idx.loc[new.index,'max_model_distance']=new.max_detector
idx.loc[new.index,'max_raw_distance']=np.hypot(center.x-center['dlc_hp-c_x'],center.y-center['dlc_hp-c_y']).groupby(center.trial).max()
idx.loc[new.index,'audit_flag']=(idx.prior_flag|idx.max_raw_distance.gt(40)|idx.max_model_distance.gt(20)|idx.two_method_delta.gt(4)).loc[new.index]
center['method']=center.trial.map(idx.method)
center['tier']='motion_only'
center['audit_flag']=center.trial.map(idx.audit_flag)
center=center.rename(columns={'dx':'dx_from_reference','dy':'dy_from_reference'})
center.to_csv(dest/'review_coordinates.csv.gz',index=False)
# Copy the old CSV lines intact, including floating point precision.
import gzip
shutil.copyfile(base/'center_paths.csv.gz',dest/'center_paths.csv.gz')
with gzip.open(base/'movement_paths.csv.gz','rt') as src,gzip.open(dest/'movement_paths.csv.gz','wt') as f:
    shutil.copyfileobj(src,f)
    center[old.columns].to_csv(f,header=False,index=False)
# %% Strictly separate per-marker files. No displacement refers to a different landmark at any subsequent time.
for part,name in [(1,'left'),(2,'right')]:
    a=q[q.part==part].set_index('trial')
    idx[name+'_complete']=idx.index.isin(a.index)
    idx[name+'_flag']=idx.index.isin(a.index[a.marker_flag])
    side=p[p.part==part].copy()
    side['marker']=name
    side['marker_flag']=side.trial.map(a.marker_flag)
    side=side.rename(columns={'dx':'dx_from_reference','dy':'dy_from_reference'})
    side[['trial','session','frame0','counter','sound_ms','exit_ms','reference','marker','x','y','dx_from_reference','dy_from_reference',
          'method','marker_flag','rt_ms','rt_band','choice']].to_csv(dest/(name+'_fitting_paths.csv.gz'),index=False)
zoom=pd.read_csv(dest/'targeted_paths.csv').merge(time,on=['trial','k'],validate='1:1')
za=pd.read_csv(dest/'targeted_audit.csv').set_index('trial')
idx['zoom_feature']=za.feature
idx['zoom_review']=idx.index.isin(za.index[za.max_from_selected.gt(4)])
zoom['review_only']=zoom.trial.map(idx.zoom_review)
zoom=zoom.rename(columns={'name':'feature','dx':'dx_from_reference','dy':'dy_from_reference'})
zoom[['trial','session','frame0','counter','sound_ms','exit_ms','reference','feature','x','y','dx_from_reference','dy_from_reference','review_only']].to_csv(dest/'zoom_paths.csv',index=False)
idx['any_side']=idx.left_complete|idx.right_complete
idx['full_feature']=idx.has_motion|idx.any_side|(idx.zoom_feature.notna()&~idx.zoom_review)
idx['coverage']=np.select([idx.has_center,idx.has_motion,idx.any_side,idx.zoom_review,idx.zoom_feature.notna(),idx.camera_exclusion],
    ['center','motion_only','outer_only','review_only','zoom_only','camera_gap'],default='interrupted')
idx['final_pass_target']=target
assert not idx.loc[za.index,['any_side','has_motion']].any().any()
idx.to_csv(dest/'trial_index.csv')
idx[target].to_csv(dest/'decisions_275.csv')
idx[~idx.has_motion].to_csv(dest/'no_center_motion.csv')
idx[~idx.full_feature].to_csv(dest/'remaining.csv')
idx[idx.audit_flag].to_csv(dest/'flagged.csv')
# Keep all usable shorter tracks for markers that did not have a full trajectory, with separate segment origins.
u=pd.read_csv(dest/'segment_coordinates.csv.gz')
u=u[u.trial.isin(idx.index[target])].merge(q[keys].assign(full=True),on=keys,how='left')
u=u[u.full.isna()].drop(columns='full').merge(time,on=['trial','k'],validate='m:1')
u['feature']=u.part.map({0:'central_region',1:'left',2:'right'})
u['segment_start_frame0']=u.frame0-u.k+u.begin
u['sound_anchored']=u.begin.eq(0)
u=u.rename(columns={'dx':'segment_dx','dy':'segment_dy'})
u[['trial','session','frame0','counter','sound_ms','exit_ms','feature','segment_start_frame0','sound_anchored','x','y','segment_dx','segment_dy']].to_csv(dest/'partial_paths.csv.gz',index=False)
# %% Summaries. Keep the original RT split and trial weighting.
for name in ['rt_band','session','choice','success']:
    rows=[]
    for label,v in [*idx.groupby(name,sort=False),('All',idx)]:
        row=dict(group=label,mapped=len(v),centers=v.has_center.sum(),previous=(~v.final_pass_target).sum(),added_motion=(v.final_pass_target&v.has_motion).sum(),
                 movement=v.has_motion.sum(),left=v.left_complete.sum(),right=v.right_complete.sum(),both=(v.left_complete&v.right_complete).sum(),
                 outer_only=v.coverage.eq('outer_only').sum(),zoom_only=v.coverage.eq('zoom_only').sum(),any_feature=v.full_feature.sum(),
                 review_only=v.zoom_review.sum(),partial=v.coverage.isin(['camera_gap','interrupted']).sum(),movement_pct=100*v.has_motion.mean(),any_pct=100*v.full_feature.mean())
        rows.append(row)
    summary=pd.DataFrame(rows)
    summary.to_csv(dest/('by_'+name+'.csv'),index=False)
    if name=='rt_band':print(summary.round(2).to_string(index=False))
print(idx[target].coverage.value_counts(),idx[target].audit_flag.sum(),idx.left_flag.sum(),idx.right_flag.sum())
print('unresolved',idx.index[~idx.full_feature].tolist())
