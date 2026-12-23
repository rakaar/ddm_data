# %% Independent check of previously frozen inputs, cohorts, timing, exported trajectories and disjoint training sets.
from video import pd,np,out
from pathlib import Path
import hashlib

prior = out/'recovery'
dest = prior/'extension'
for manifest in [dest/'frozen.sha256',prior/'original.sha256']:
    for line in manifest.read_text().splitlines():
        digest,name = line.split('  ',1)
        with (dest/name).open('rb') as file:
            assert hashlib.file_digest(file,'sha256').hexdigest()==digest,name
s = pd.read_csv(dest/'trial_index.csv').set_index('trial')
orig = pd.read_csv(out/'all/trial_index.csv').set_index('trial')
a = pd.read_csv(prior/'expanded_paths.csv.gz')
b = pd.read_csv(dest/'center_paths.csv.gz')
m = pd.read_csv(dest/'movement_paths.csv.gz')
assert 'x' not in m and 'y' not in m
assert len(s)==8424 and s.index.is_unique and s.index.equals(orig.index)
for col in ['session','choice','success','rt_band','rt_ms','reference_frame0','exit_last_frame0']:
    assert s[col].equals(orig[col])
assert orig.animal.eq(93).all() and orig.session_type.eq(7).all() and orig.LED_trial.fillna(0).eq(0).all()
assert orig.rt_ms.between(0,600).all() and orig.response_poke.isin([2,3]).all() and orig.success.isin([-1,1]).all()
assert s.session.nunique()==27 and s.tier.value_counts().to_dict()==dict(original=6119,first_recovery=617,new_center=1265,motion_only=148,unresolved=275)
assert s.role.str.startswith('fit').sum()==5457 and s.role.str.contains('control').sum()==662
assert s.loc[s.role.str.startswith('fit')].tier.eq('original').all()
assert set(s[s.role=='session_control'].session)=={31,43} and not s.loc[s.role.str.startswith('fit')].session.isin([31,43]).any()
assert set(a.trial)==set(s.index[s.tier.isin(['original','first_recovery'])])
subset = b[b.trial.isin(a.trial)]
pd.testing.assert_frame_equal(subset.drop(columns='tier').reset_index(drop=True),a.drop(columns='tier').reset_index(drop=True),check_exact=False,atol=1e-8,rtol=0.)
assert set(s.index[s.shortlist])==set(pd.read_csv(prior/'review_shortlist.csv').trial)
assert s.loc[s.shortlist].has_center.all() and s.loc[s.shortlist].backcheck.eq(True).sum()==106
assert set(s.index[s.camera_exclusion])=={18851,19768} and not s.loc[s.camera_exclusion].has_motion.any()
meta = pd.read_csv(out/'all/frames.csv.gz',usecols=['trial','frame0','counter','gap_before','sound_ms','exit_ms','reference'])
for table,mask in [(b,s.has_center),(m,s.has_motion)]:
    accepted = s[mask].sort_index()
    assert set(table.trial)==set(accepted.index) and not table.duplicated(['trial','frame0']).any()
    assert table.tier.eq(table.trial.map(s.tier)).all() and table.audit_flag.eq(table.trial.map(s.audit_flag)).all()
    assert table.choice.eq(table.trial.map(s.choice)).all()
    valid = table.merge(meta,on=['trial','frame0'],how='left',validate='1:1',suffixes=['','_source'])
    for key in ['sound_ms','exit_ms','reference']:
        assert valid[key].equals(valid[key+'_source'])
    g = valid.groupby('trial')
    assert g.size().eq(accepted.exit_last_frame0-accepted.reference_frame0+1).all()
    assert g.frame0.first().eq(accepted.reference_frame0).all() and g.frame0.last().eq(accepted.exit_last_frame0).all()
    assert g.reference.sum().eq(1).all() and g.reference.first().all()
    assert g.counter.diff()[~valid.reference].eq(1).all() and g.frame0.diff()[~valid.reference].eq(1).all()
    assert not valid.loc[~valid.reference,'gap_before'].any()
    assert g.sound_ms.diff()[~valid.reference].between(0,13.00001,inclusive='right').all()
    assert g.exit_ms.last().between(-13,0).all() and g.sound_ms.first().between(-13,0).all()
    assert np.isfinite(valid[['dx_from_reference','dy_from_reference']]).all().all()
    assert np.hypot(g.dx_from_reference.diff(),g.dy_from_reference.diff()).dropna().le(40.00001).all()
    assert (valid.loc[valid.reference,['dx_from_reference','dy_from_reference']]==0).all().all()
for k in ['x','y']:
    assert np.allclose(b[k]-b.groupby('trial')[k].transform('first'),b['d'+k+'_from_reference'],atol=2e-6,rtol=0)
pd.testing.assert_frame_equal(m[m.tier!='motion_only'].reset_index(drop=True),b.drop(columns=['x','y']).reset_index(drop=True))
print('Passed all camera, subject, split, frozen-file, uniqueness, trajectory, and cohort checks.')
print('Center',b.trial.nunique(),len(b),'movement',m.trial.nunique(),len(m))
print('Without flags',b[~b.audit_flag].trial.nunique(),m[~m.audit_flag].trial.nunique())
