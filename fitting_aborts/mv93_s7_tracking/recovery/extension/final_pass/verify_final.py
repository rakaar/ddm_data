# %% Verify the exported files independently against the previous release, original camera clocks and trial manifest.
from video import pd,np,out
import hashlib, gzip
base=out/'recovery'/'extension'
dest=base/'final_pass'
for row in (dest/'previous.sha256').read_text().splitlines():
    digest,name=row.split('  ',1)
    with (dest/name).open('rb') as src:assert hashlib.file_digest(src,'sha256').hexdigest()==digest,name
assert (dest/'center_paths.csv.gz').read_bytes()==(base/'center_paths.csv.gz').read_bytes()
with gzip.open(dest/'movement_paths.csv.gz','rb') as data,gzip.open(base/'movement_paths.csv.gz','rb') as old:
    original=old.read()
    assert data.read(len(original))==original

s=pd.read_csv(dest/'trial_index.csv').set_index('trial')
prior=pd.read_csv(base/'trial_index.csv').set_index('trial')
raw=pd.read_csv(out/'all/trial_index.csv').set_index('trial')
assert s.index.is_unique and s.index.equals(prior.index) and s.index.equals(raw.index) and len(s)==8424
assert raw.animal.eq(93).all() and raw.session_type.eq(7).all() and raw.LED_trial.fillna(0).eq(0).all()
assert raw.rt_ms.between(0,600).all() and raw.response_poke.isin([2,3]).all() and raw.success.isin([-1,1]).all()
for col in ['session','choice','success','rt_band','rt_ms','reference_frame0','exit_last_frame0']:
    assert s[col].equals(raw[col]),col
for col in ['tier','method','has_center','has_motion','audit_flag']:
    assert s.loc[prior.has_motion,col].equals(prior.loc[prior.has_motion,col])
assert s.has_center.equals(prior.has_center)
assert set(s.index[s.final_pass_target])==set(pd.read_csv(base/'unresolved.csv').trial)
assert s.loc[s.final_pass_target,'coverage'].value_counts().to_dict()==dict(motion_only=130,outer_only=134,zoom_only=8,camera_gap=2,interrupted=1)
assert set(s.index[~s.full_feature])=={18851,19768,27929}
assert (s.has_motion|s.left_complete|s.right_complete|s.zoom_feature.notna()).equals(s.full_feature)
assert set(s.index[s.camera_exclusion])=={18851,19768}
clock=pd.read_csv(out/'all/frames.csv.gz',usecols=['trial','frame0','counter','gap_before','sound_ms','exit_ms','reference'])
for name,mask in [('center_paths.csv.gz',s.has_center),('movement_paths.csv.gz',s.has_motion),('left_fitting_paths.csv.gz',s.left_complete),('right_fitting_paths.csv.gz',s.right_complete),('zoom_paths.csv',s.zoom_feature.notna())]:
    a=pd.read_csv(dest/name)
    assert a.trial.nunique()==mask.sum() and set(a.trial)==set(s.index[mask])
    assert not a.duplicated(['trial','frame0']).any()
    assert not a.trial.isin(s.index[s.camera_exclusion]).any()
    joined=a.merge(clock,on=['trial','frame0'],how='left',validate='1:1',suffixes=['','_cam'])
    for c in ['reference','sound_ms','exit_ms']+(['counter'] if 'counter' in a else []):
        assert joined[c].equals(joined[c+'_cam'])
    for c in ['session','choice','rt_ms','rt_band','audit_flag','method','tier']:
        if c in a and (c!='method' or 'marker' not in a):
            assert (a[c]==a.trial.map(s[c])).all(),c
    g=joined.groupby('trial')
    b=s[mask].sort_index()
    assert g.size().eq(b.exit_last_frame0-b.reference_frame0+1).all()
    assert g.frame0.first().eq(b.reference_frame0).all() and g.frame0.last().eq(b.exit_last_frame0).all()
    assert g.reference.sum().eq(1).all() and g.reference.first().all()
    assert not joined.loc[~joined.reference,'gap_before'].any()
    assert g.counter.diff()[~joined.reference].eq(1).all() and g.frame0.diff()[~joined.reference].eq(1).all()
    assert g.sound_ms.diff()[~joined.reference].between(0,13.00001,inclusive='right').all()
    assert g.exit_ms.last().between(-13,0).all() and g.sound_ms.first().between(-13,0).all()
    assert np.hypot(g.dx_from_reference.diff(),g.dy_from_reference.diff()).dropna().le(40.00001).all()
    assert np.isfinite(a[['dx_from_reference','dy_from_reference']]).all().all()
    assert (a.loc[a.reference,['dx_from_reference','dy_from_reference']]==0).all().all()
    if name.startswith('movement'):
        assert 'x' not in a and 'y' not in a
        print('Movement without flags',a[~a.audit_flag].trial.nunique())
    else:
        for c in ['x','y']:
            assert np.allclose(joined[c]-g[c].transform('first'),joined['d'+c+'_from_reference'],atol=2e-6,rtol=0.)
    print(name,len(a),'frames',a.trial.nunique(),'trials')
p=pd.read_csv(dest/'partial_paths.csv.gz')
assert not p.duplicated(['trial','frame0','feature']).any()
c=p.merge(clock,on=['trial','frame0','counter','sound_ms','exit_ms'],validate='m:1')
assert len(c)==len(p)
group=c.groupby(['trial','feature','segment_start_frame0'])
assert group.size().min()>=2
assert group.counter.diff().dropna().eq(1).all() and group.frame0.diff().dropna().eq(1).all()
assert group.sound_ms.diff().dropna().between(0,13,inclusive='right').all()
assert (c.sound_anchored==(c.segment_start_frame0==c.trial.map(s.reference_frame0))).all()
for coord in ('x','y'):
    assert np.allclose(c[coord]-group[coord].transform('first'),c['segment_d'+coord],atol=1.e-6,rtol=0.)
assert set(c[c.trial==18851].segment_start_frame0)=={113702,113735}
assert c[c.trial==19768].frame0.max()==469227
assert c[c.trial==27929].frame0.nunique()==43
print('Verified all hashes, trial filters, full paths and',len(c),'segment rows. No joined gaps.')
