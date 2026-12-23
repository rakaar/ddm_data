# %% Reconstruct the reference-to-exit segment with the saved, uninterrupted patch measurements.
from video import np,pd,out
import sys
dest = out/'recovery'
s = pd.read_csv(dest/'screen.csv').set_index('trial')
f = pd.read_csv(out/'all/frames.csv.gz',usecols=['trial','frame0','patch_dx','patch_dy','pair_reason','gap_before','dlc_hp-c_x','dlc_hp-c_y','reference'])
d = s[s.wide_recovered|s.sol_reference].copy()
d['method'] = np.where(d.wide_recovered,'wide_pre','pending')
d['seed_x'] = d.wide_x.where(d.wide_recovered)
d['seed_y'] = d.wide_y.where(d.wide_recovered)
for key in sys.argv[1:]:
    r = pd.read_csv(dest/key/'consensus.csv')
    r = r[r.role=='reference'].set_index('trial')
    assert d.loc[r.index].sol_reference.all() and d.loc[r.index].method.eq('pending').all()
    assert r.frame0.eq(d.loc[r.index].reference_frame0).all()
    d.loc[r.index,'method'] = np.where(r.consensus,'sol_pre','no_consensus')
    d.loc[r.index,['seed_x','seed_y','ab_px']] = r[['sol_x','sol_y','ab_px']].values
    d.loc[r.index,'batch'] = key
a = f[f.trial.isin(d.index) & (f.frame0>=f.trial.map(d.reference_frame0)) & (f.frame0<=f.trial.map(d.exit_last_frame0))].copy()
assert d.valid_after.all() and a.loc[~a.reference,'pair_reason'].eq('ok').all()
assert a.groupby('trial').size().eq(d.to_exit_pairs.sort_index()+1).all()
for axis in ['x','y']:
    step = a['patch_d'+axis].mask(a.reference,0)
    a[axis] = a.trial.map(d['seed_'+axis])+step.groupby(a.trial).cumsum()
a['offset'] = np.hypot(a.x-a['dlc_hp-c_x'],a.y-a['dlc_hp-c_y'])
d['max_offset'] = a.groupby('trial').offset.max()
d['ref_offset'] = a[a.reference].set_index('trial').offset
assert (d[d.wide_recovered].max_offset<=20).all()
d.loc[d.method.eq('sol_pre') & ~((d.max_offset<=20)&(d.ref_offset<=10)),'method'] = 'offset'
d['sol_proposal_only'] = d.method.eq('sol_pre')
d['recovered'] = d.method.eq('wide_pre')
d.to_csv(dest/'anchor_checks.csv')
a[a.trial.isin(d[d.recovered].index)][['trial','frame0','x','y','offset']].to_csv(dest/'anchor_points.csv.gz',index=False)
print(pd.crosstab(d.method,d.rt_band))
