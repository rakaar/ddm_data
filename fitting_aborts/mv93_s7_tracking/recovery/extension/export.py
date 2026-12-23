# %% Produce disjoint sets. An earlier successful method wins. Comparisons never replace the original estimates.
from video import pd,np,out
from pathlib import Path
import hashlib

prior = out/'recovery'
dest = prior/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
s = pd.read_csv(out/'all/trial_index.csv').set_index('trial')
s = s[['session','date','rt_ms','rt_band','choice','success','reason','reference_frame0','exit_last_frame0','filename','camera_csv']].join(split[['role','shortlist','old_tier']])
earlier = pd.read_csv(prior/'trial_decisions.csv').set_index('trial')
s['previous_decision'] = earlier.decision
s['tier'] = s.old_tier.replace({'recovered':'first_recovery','review_only':'unresolved'})
s['method'] = s.tier
s.loc[s.tier=='first_recovery','method'] = earlier.decision
assert s.index.is_unique and len(s)==8424 and s.role.eq('target').equals(s.tier.eq('unresolved'))
tested = s.role.isin(['target','session_control','trial_control'])
s['selection'] = 'unresolved'
s['backcheck'] = pd.read_csv(dest/'shortlist_checks.csv').set_index('trial').backcheck
s.loc[s.backcheck.eq(True),'selection'] = 'reverse_template'
for key,filename in [('feature','checks'),('pair','registration'),('window','anchor_results'),('fittings','rigid_checks'),('fixed','direct_checks'),('rotation','rotation_checks')]:
    s[key+'_status'] = pd.read_csv(dest/(filename+'.csv')).set_index('trial').status
    s.loc[tested & s.selection.eq('unresolved') & s[key+'_status'].eq('passed'),'selection'] = key
for key in ['window','fittings','fixed','rotation']:
    s.loc[tested & s.selection.eq('unresolved') & s[key+'_status'].eq('motion_only'),'selection'] = key+'_relative'
targets = s.role.eq('target')
s.loc[targets,'method'] = s.selection
s.loc[targets & s.selection.ne('unresolved'),'tier'] = 'new_center'
s.loc[targets & s.selection.str.endswith('_relative'),'tier'] = 'motion_only'
s['has_center'] = s.tier.isin(['original','first_recovery','new_center'])
s['has_motion'] = s.has_center | s.tier.eq('motion_only')
s['prior_flag'] = s.index.isin(pd.read_csv(prior/'review_flags.csv').trial)
s['camera_exclusion'] = s.feature_status.eq('camera_gap')
assert s.loc[s.shortlist].has_center.all() and s.shortlist.sum()==108
assert not s.loc[s.camera_exclusion].has_motion.any()
sources = {'reverse_template':prior/'review_only_paths.csv.gz','feature':dest/'measured.csv.gz',
           'pair':dest/'registration_points.csv.gz','window':dest/'anchor_measured.csv.gz',
           'fittings':dest/'rigid_points.csv.gz','fixed':dest/'direct_points.csv.gz','rotation':dest/'rotation_points.csv.gz'}
parts = []
for k,file in sources.items():
    raw = pd.read_csv(file,usecols=['trial','frame0','x','y'])
    selected = s[tested & s.selection.isin([k,k+'_relative'])].index
    piece = raw[raw.trial.isin(selected)].copy()
    assert set(piece.trial)==set(selected)
    parts.append(piece)
paths = pd.concat(parts,ignore_index=True).sort_values(['trial','frame0'])
f = pd.read_csv(out/'all/frames.csv.gz',usecols=['trial','frame0','session','sound_ms','exit_ms','reference','counter','gap_before','dlc_hp-c_x','dlc_hp-c_y','dlc_hp-c_score'])
paths = paths.merge(f,on=['trial','frame0'],how='left',validate='1:1')
g = paths.groupby('trial')
for axis in ['x','y']:
    paths['d'+axis+'_from_reference'] = paths[axis]-g[axis].transform('first')
paths['raw_distance'] = np.hypot(paths.x-paths['dlc_hp-c_x'],paths.y-paths['dlc_hp-c_y'])
paths['raw_step'] = np.hypot(g.x.diff(),g.y.diff())
assert paths.raw_step.dropna().le(40.00001).all()
counts = g.size()
info = s.loc[counts.index]
assert counts.eq(info.exit_last_frame0-info.reference_frame0+1).all()
assert g.frame0.first().eq(info.reference_frame0).all() and g.frame0.last().eq(info.exit_last_frame0).all()
assert g.reference.sum().eq(1).all() and g.reference.first().all()
assert g.frame0.diff()[~paths.reference].eq(1).all() and g.counter.diff()[~paths.reference].eq(1).all()
assert not paths.loc[~paths.reference,'gap_before'].any() and g.sound_ms.diff()[~paths.reference].between(0,13.00001).all()
assert g.sound_ms.first().between(-13,0).all() and g.exit_ms.last().between(-13,0).all()
assert np.isfinite(paths[['x','y','sound_ms','exit_ms']]).all().all()
# %% Held-out comparisons. Report one maximum error per trial alongside coverage of ALL controls.
old = pd.read_csv(prior/'expanded_paths.csv.gz')
controls = s[s.role.str.contains('control')][['role','session','selection']].copy()
v = paths[paths.trial.isin(controls.index)].merge(old,on=['trial','frame0'],suffixes=['','_old'],validate='1:1')
v['position'] = np.hypot(v.x-v.x_old,v.y-v.y_old)
v['movement'] = np.hypot(v.dx_from_reference-v.dx_from_reference_old,v.dy_from_reference-v.dy_from_reference_old)
controls[['max_position_px','max_movement_px']] = v.groupby('trial')[['position','movement']].max()
controls['center'] = ~controls.selection.str.endswith('_relative')&controls.selection.ne('unresolved')
controls['motion'] = controls.selection.ne('unresolved')
controls.to_csv(dest/'control_trials.csv')
print(controls.groupby('role').agg(total=('role','size'),center=('center','sum'),motion=('motion','sum')).to_string())
print('center controls',controls[controls.center][['max_position_px','max_movement_px']].quantile([.50,.95,1]).round(3))
print('motion controls',controls[controls.motion].max_movement_px.quantile([.50,.95,1]).round(3))
# %% Keep endpoint discrepancies, primary flags and large model disagreements visible for sensitivity checks.
p = paths[paths.trial.isin(s.index[targets])].copy()
p = p.merge(pd.read_csv(dest/'inference.csv.gz',usecols=['trial','frame0','mean_x','mean_y','ab']),on=['trial','frame0'],validate='1:1')
p['center_distance'] = np.hypot(p.x-p.mean_x,p.y-p.mean_y)
s['max_raw_distance'] = p.groupby('trial').raw_distance.max()
s['max_model_distance'] = p.groupby('trial').center_distance.max()
# Compare two methods only when both yielded full tracks under their respective checks.
c = pd.read_csv(dest/'measured.csv.gz',usecols=['trial','frame0','x','y']).merge(
    pd.read_csv(dest/'registration_points.csv.gz',usecols=['trial','frame0','x','y']),on=['trial','frame0'],validate='1:1')
c = c[c.trial.isin(s.index[targets & s.feature_status.eq('passed') & s.pair_status.eq('passed')])]
for axis in ['x','y']:
    diff = c[axis+'_x']-c[axis+'_y']
    c['d'+axis] = diff-diff.groupby(c.trial).transform('first')
s['two_method_delta'] = np.hypot(c.dx,c.dy).groupby(c.trial).max()
s['audit_flag'] = s.prior_flag | s.two_method_delta.gt(4) | s.max_raw_distance.gt(40) | s.max_model_distance.gt(20)
s['no_center_check'] = s.tier.eq('motion_only')
s = s.drop(columns=['selection'])
s.to_csv(dest/'trial_index.csv')
s[targets].to_csv(dest/'new_decisions.csv')
s[s.shortlist].to_csv(dest/'shortlist_decisions.csv')
s[~s.has_motion].to_csv(dest/'unresolved.csv')
s[s.audit_flag].to_csv(dest/'flagged.csv')
for col in ['tier','method','rt_ms','rt_band','choice','audit_flag']:
    p[col] = p.trial.map(s[col])
p.to_csv(dest/'review_coordinates.csv.gz',index=False,float_format='%.7f')
# Motion-only estimates are never exported as absolute landmark positions for analysis.
old['tier'] = old.trial.map(s.tier)
original_columns = old.columns
center = pd.concat([old,p.loc[p.tier=='new_center',original_columns]],ignore_index=True)
center = center.sort_values(['trial','frame0'])
center.to_csv(dest/'center_paths.csv.gz',index=False)
motion = pd.concat([center,p.loc[p.tier=='motion_only',original_columns]],ignore_index=True)
motion = motion.drop(columns=['x','y']).sort_values(['trial','frame0'])
motion.to_csv(dest/'movement_paths.csv.gz',index=False)
print('center, movement frames',len(center),len(motion))
for col in ['rt_band','session','choice','success']:
    table = pd.crosstab(s[col],s.tier,margins=True)[['original','first_recovery','new_center','motion_only','unresolved','All']]
    table['centers'] = table.original+table.first_recovery+table.new_center
    table['motion'] = table.centers+table.motion_only
    table['center_pct'] = 100*table.centers/table.All
    table['motion_pct'] = 100*table.motion/table.All
    table.to_csv(dest/('by_'+col+'.csv'))
    if col!='session':
        print(table.round(2).to_string())
print(pd.crosstab(s.method,s.audit_flag).to_string())
