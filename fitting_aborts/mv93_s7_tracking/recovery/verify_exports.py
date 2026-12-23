# %% Re-read exports independently of construction and create an analysis file with explicit tiers.
from video import np,pd,out
import hashlib
folder = out/'recovery'
for line in (folder/'original.sha256').read_text().splitlines():
    digest,name = line.split('  ',1)
    with open(name,'rb') as file:
        assert hashlib.file_digest(file,'sha256').hexdigest()==digest,name
primary = pd.read_csv(out/'all/retained_paths.csv.gz')
s = pd.read_csv(out/'all/trial_index.csv').set_index('trial')
dec = pd.read_csv(folder/'trial_decisions.csv').set_index('trial')
index = pd.read_csv(folder/'coverage_index.csv').set_index('trial')
assert len(index)==len(s)==8424 and index.index.equals(s.index)
assert len(dec)==2305 and set(dec.index)==set(s.index[~s.through_exit])
assert index.through_exit.equals(s.through_exit) and index.tier.eq('original').equals(s.through_exit.rename('tier'))
assert set(primary.trial)==set(index.index[index.through_exit])
assert s.rt_ms.between(0,600).all() and s.LED_trial.fillna(0).eq(0).all() and s.session_type.eq(7).all()
assert s.animal.eq(93).all() and s.response_poke.isin([2,3]).all() and s.success.isin([-1,1]).all()
added = pd.read_csv(folder/'recovered_paths.csv.gz')
other = pd.read_csv(folder/'review_only_paths.csv.gz')
for name,q in [('recovered',added),('review_only',other)]:
    assert set(q.trial)==set(dec.index[dec.tier.eq(name)])
    assert q.tier.eq(name).all() and not q.duplicated(['trial','frame0']).any()
    assert q.groupby('trial').frame0.first().eq(s.reference_frame0.reindex(sorted(q.trial.unique()))).all()
    assert q.groupby('trial').frame0.last().eq(s.exit_last_frame0.reindex(sorted(q.trial.unique()))).all()
    for col in ['counter','frame0']:
        assert q.groupby('trial')[col].diff()[~q.reference].eq(1).all()
    assert q[q.reference].sound_ms.between(-13,0).all() and q.exit_ms.le(0).all()
    assert q.groupby('trial').exit_ms.last().ge(-13).all() and q.offset.le(20.00001).all()
    optical = q[q.decision!='wide_pre']
    assert optical[~optical.reference].min_corr.ge(.7999999).all()
    assert optical.lk_return.le(1.00001).all() and optical.lk_error.le(1.50001).all() and optical.lk_accum.le(4.00001).all()
    assert optical.lag_error.dropna().le(3.00001).all()
    end = optical.groupby('trial').tail(5)
    counts = ((end['dlc_hp-c_score']>=.5)&(end.offset<=10)).groupby(end.trial).sum()
    assert (counts>=3).eq(name=='recovered').all()
    assert (q.loc[(q.decision=='wide_pre')&~q.reference,'pair_reason']=='ok').all()
    for axis in ['x','y']:
        assert np.allclose(q['d'+axis+'_from_reference'],q[axis]-q.groupby('trial')[axis].transform('first'),rtol=0,atol=.000001)
allpaths = pd.concat([primary,added[primary.columns]],ignore_index=True).sort_values(['trial','frame0'])
allpaths['tier'] = allpaths.trial.map(index.tier)
allpaths['method'] = allpaths.trial.map(dec.decision).fillna('original')
allpaths['rt_ms'] = allpaths.trial.map(s.rt_ms)
allpaths['rt_band'] = allpaths.trial.map(s.rt_band)
allpaths['choice'] = allpaths.trial.map(s.choice)
assert set(allpaths.trial)==set(index.index[index.with_recovery])
assert not allpaths.duplicated(['trial','frame0']).any()
# Flags report later disagreement. Outcome-independent screening counts stay fixed.
comparison = pd.read_csv(folder/'audit_locations.csv').set_index('trial')
exit_checks = pd.read_csv(folder/'exit_appearance.csv').set_index('trial')
flags = dec[['session','rt_ms','rt_band','tier','decision','exit_last_frame0']].copy()
flags['sol_distance'] = comparison.vs_track
flags['sol_frame0'] = comparison.frame0
flags['exit_template_distance'] = exit_checks.distance_to_path.where(exit_checks.use)
flags['extra_exit_support'] = flags.index.isin(exit_checks[exit_checks.extra_support].index)
flags['audit_flag'] = flags.sol_distance.gt(20) | flags.exit_template_distance.gt(20)
flags[flags.audit_flag].to_csv(folder/'review_flags.csv')
flags[(flags.tier=='review_only') & flags.extra_exit_support].to_csv(folder/'review_shortlist.csv')
allpaths['audit_flag'] = allpaths.trial.isin(flags[flags.audit_flag].index)
assert not allpaths[allpaths.audit_flag].tier.eq('original').any()
print('Flags for optional sensitivity check',flags[flags.audit_flag].groupby('tier').size().to_dict())
allpaths.to_csv(folder/'expanded_paths.csv.gz',index=False)
print('Original files unchanged. All export checks passed.',len(allpaths),'frames,',allpaths.trial.nunique(),'unique trials.')
