# %% Disjoint recovery classifications. Sol labels never enter the estimated paths or their inclusion.
from video import out,pd,np
folder = out/'recovery'
s = pd.read_csv(folder/'screen.csv').set_index('trial')
s = s[~s.through_exit].copy()
original = pd.read_csv(out/'all/trial_index.csv').set_index('trial')
f = pd.read_csv(out/'all/frames.csv.gz',usecols=['trial','session','frame0','sound_ms','exit_ms','reference','counter',
                                               'gap_before','dlc_hp-c_score','dlc_hp-c_x','dlc_hp-c_y','pair_reason'])
runs = ['optical','precheck','template']
checks = pd.concat([pd.read_csv(folder/(k+'_checks.csv')).assign(run=k) for k in runs],ignore_index=True)
points = pd.concat([pd.read_csv(folder/(k+'_points.csv.gz')).assign(run=k) for k in runs],ignore_index=True)
control = points[points.trial.isin(checks.loc[checks.control,'trial'])]
match = control.merge(pd.read_csv(out/'all/retained_paths.csv.gz'),on=['trial','frame0'],validate='1:1')
assert len(match)==len(control) and match.trial.nunique()==120
match['difference'] = np.hypot(match.x_x-match.x_y,match.y_x-match.y_y)
match.groupby('trial').difference.agg(['max','median','size']).to_csv(folder/'positive_controls.csv')
# Later template seeds replace only a provisional single-DLC origin. Never select by which path passed.
assert checks[checks.duplicated('trial',keep='last')].seed.eq('provisional').all()
d = checks[~checks.control].drop_duplicates('trial',keep='last').set_index('trial')
assert set(d.index)==set(s.index[~s.wide_recovered])
a = pd.read_csv(folder/'anchor_checks.csv').set_index('trial')
s['source'] = d.run
s['seed'] = d.seed
s['motion_status'] = d.status
s['max_dlc_distance_px'] = d.max_offset
s['strong_final_frames'] = d.end_support
s['tier'] = 'unresolved'
s['decision'] = d.status
s.loc[s.motion_status.eq('complete') & (s.max_dlc_distance_px>20),'decision'] = 'dlc_offset'
s.loc[s.seed=='provisional','decision'] = 'no_verified_reference'
good = (s.motion_status=='complete') & ~s.seed.isin(['provisional','unavailable']) & (s.max_dlc_distance_px<=20)
assert d.loc[s.index[good]].ref_offset.le(10).all()
s.loc[good,'tier'] = 'review_only'
s.loc[good,'decision'] = 'limited_exit_support'
s.loc[good & (s.strong_final_frames>=3),'tier'] = 'recovered'
s.loc[good & (s.strong_final_frames>=3),'decision'] = 'optical_supported'
w = s.wide_recovered
s.loc[w,['tier','decision','source','seed','motion_status']] = ['recovered','wide_pre','anchor','wide','complete']
s.loc[w,'max_dlc_distance_px'] = a.loc[s.index[w],'max_offset']
assert not s.decision.isin(['complete']).any() and not s.decision.isna().any()
assert len(s)==2305 and s.index.is_unique and original.loc[s.index].through_exit.eq(False).all()
s['recovered'] = s.tier.eq('recovered')
s['review_only'] = s.tier.eq('review_only')
s['unresolved'] = s.tier.eq('unresolved')
s['original_reason'] = s.reason
cols = ['session','date','rt_band','rt_ms','choice','success','original_reason','tier','decision','source','seed','motion_status',
        'max_dlc_distance_px','strong_final_frames','reference_frame0','exit_last_frame0','bad_links','filename','camera_csv']
s[cols].to_csv(folder/'trial_decisions.csv')
print(pd.crosstab(s.decision,s.rt_band,margins=True))
print(pd.crosstab(s.original_reason,s.tier,margins=True))
p = points[points.run==points.trial.map(s.source)]
b = pd.read_csv(folder/'anchor_points.csv.gz')
b = b[b.trial.isin(s.index[w])]
p = pd.concat([p,b],ignore_index=True)
p = p[p.trial.isin(s.index[~s.unresolved])].copy()
p = p.merge(f,on=['trial','frame0'],how='left',validate='1:1').sort_values(['trial','frame0'])
p['tier'] = p.trial.map(s.tier)
p['seed'] = p.trial.map(s.seed)
p['decision'] = p.trial.map(s.decision)
p['offset'] = np.hypot(p.x-p['dlc_hp-c_x'],p.y-p['dlc_hp-c_y'])
for axis in ['x','y']:
    p['d'+axis+'_from_reference'] = p[axis]-p[axis].groupby(p.trial).transform('first')
accepted = s[~s.unresolved].sort_index()
g = p.groupby('trial')
assert g.size().eq(accepted.to_exit_pairs+1).all()
assert g.frame0.first().eq(accepted.reference_frame0).all() and g.frame0.last().eq(accepted.exit_last_frame0).all()
assert g.reference.sum().eq(1).all() and g.reference.first().all()
assert g.counter.diff()[~p.reference].eq(1).all() and g.frame0.diff()[~p.reference].eq(1).all()
assert g.sound_ms.diff()[~p.reference].between(0,13.000001).all() and not p.loc[~p.reference,'gap_before'].any()
assert accepted.exit_covered.all() and g.exit_ms.last().between(-13.00001,.00001).all()
assert p.offset.le(20.00001).all() and np.isfinite(p[['x','y']]).all().all()
assert np.hypot(g.x.diff(),g.y.diff())[~p.reference].le(40.00001).all()
assert not set(p.trial)&set(original[original.through_exit].index)
for name in ['recovered','review_only']:
    v = p[p.tier==name]
    print(name,v.trial.nunique(),len(v),'frames')
    v.to_csv(folder/(name+'_paths.csv.gz'),index=False,float_format='%.7f')
index = original[['session','rt_ms','rt_band','choice','success','through_exit','reason']].copy()
index['tier'] = s.tier.reindex(index.index).fillna('original')
index['with_recovery'] = index.tier.isin(['original','recovered'])
index.to_csv(folder/'coverage_index.csv')
for col in ['rt_band','session','choice','success']:
    table = pd.crosstab(index[col],index.tier,margins=True)
    table['with_recovery'] = table.original+table.recovered
    table['primary_pct'] = 100*table.original/table.All
    table['expanded_pct'] = 100*table.with_recovery/table.All
    if col!='session':
        print(table.round(1).to_string())
    table.to_csv(folder/('coverage_by_'+col+'.csv'))
