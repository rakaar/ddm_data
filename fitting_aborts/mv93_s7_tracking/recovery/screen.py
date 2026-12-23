# %% Reproduce the original decisions from saved video motion and evaluate the wider window.
from video import np, pd, out

dest = out / 'recovery'
dest.mkdir(exist_ok=True)
s = pd.read_csv(out/'all/trial_index.csv').set_index('trial')
f = pd.read_csv(out/'all/frames.csv.gz', usecols=[
    'trial','reference','frame0','sound_ms','exit_ms','gap_before','pair_reason','path_reason',
    'dlc_hp-c_score','dlc_hp-c_x','dlc_hp-c_y','patch_dx','patch_dy','x','y'])
f['end'] = f.trial.map(s.exit_last_frame0)
post = f[(f.frame0>f.trial.map(s.reference_frame0)) & (f.frame0<=f.end)]
assert post.groupby('trial').size().eq(s.to_exit_pairs.sort_index()).all()
s['pair_clear'] = post.pair_reason.eq('ok').groupby(post.trial).all()
s['exit_covered'] = ((s.rt_ms-s.exit_last_ms)<=13) & ~f.loc[f.frame0==f.end+1].set_index('trial').gap_before
s['valid_after'] = s.pair_clear & s.exit_covered
s['first_bad_link'] = post[post.pair_reason!='ok'].drop_duplicates('trial').set_index('trial').pair_reason
s['bad_links'] = post.pair_reason.ne('ok').groupby(post.trial).sum()
pos = f[['dlc_hp-c_x','dlc_hp-c_y']].to_numpy(float)
score = f['dlc_hp-c_score'].to_numpy()
times = f.sound_ms.to_numpy()
links = f.pair_reason.to_numpy()
flow = f[['patch_dx','patch_dy']].to_numpy()
origin = np.flatnonzero(f.reference)
first = np.flatnonzero(f.frame0==f.trial.map(s.start))
last = np.flatnonzero(f.frame0==f.end)
assert np.all(f.trial.to_numpy()[origin]==s.index.to_numpy()) and len(first)==len(last)==len(origin)
assert times[first].min()>=-100.001
original = f[['x','y']].to_numpy()
for span, tag in [(5,'base'),(None,'wide')]:
    starts = np.full((len(s),2),np.nan)
    ok = np.zeros(len(s),dtype=bool)
    for k,(i,j,o) in enumerate(zip(first,last,origin)):
        cand = []
        for m in range(o, i-1 if span is None else max(i-1,o-span), -1):
            if m<o and links[m+1]!='ok':
                break
            if score[m]>=.5 and np.isfinite(pos[m]).all():
                cand.append(pos[m]+flow[m+1:o+1].sum(axis=0))
        if len(cand)<3:
            continue
        med = np.median(cand,axis=0)
        close = np.linalg.norm(np.array(cand)-med,axis=1)<=10
        if sum(close)<3 or np.linalg.norm(med-pos[o])>10 or -times[o]>13:
            continue
        anchor = np.median(np.asarray(cand)[close],axis=0)
        starts[k] = anchor
        if not s.valid_after.iloc[k]:
            continue
        newpos = anchor+np.cumsum(flow[o+1:j+1],axis=0)
        ok[k] = (np.linalg.norm(newpos-pos[o+1:j+1],axis=1)<=20).all()
        if tag=='base' and ok[k]:
            assert np.max(abs(original[o+1:j+1]-newpos))<.001
    if tag=='base':
        assert np.array_equal(np.isfinite(starts[:,0]),s.anchor_ok) and np.array_equal(ok,s.through_exit)
    s[tag+'_x'],s[tag+'_y'] = starts.T
    s[tag+'_pass'] = ok
s['wide_recovered'] = ~s.anchor_ok & s.wide_pass
s['sol_reference'] = ~s.anchor_ok & ~s.wide_recovered & s.valid_after
sample = s[s.sol_reference].sample(n=50,random_state=9307)
s['pilot_sol'] = s.index.isin(sample.index)
s.to_csv(dest/'screen.csv')
print(s.groupby('rt_band')[['through_exit','wide_recovered','sol_reference','pilot_sol']].sum())
print(s[['through_exit','wide_recovered','sol_reference','pilot_sol']].sum())
