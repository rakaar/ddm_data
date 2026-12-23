# %% Compare each blinded pair with the worst original DLC discrepancy. No label updates the trajectories.
from video import pd,np,out
import json
folder = out/'recovery'
audit = pd.read_csv(folder/'audit/consensus.csv')
v = pd.concat([pd.read_csv(folder/(k+'_paths.csv.gz')) for k in ('recovered','review_only')])
w = audit.merge(v,on=['trial','frame0'],validate='1:1')
assert len(w)==50 and w.role.eq('supported').equals(w.tier.eq('recovered'))
w['vs_track'] = np.hypot(w.sol_x-w.x,w.sol_y-w.y)
w['vs_dlc'] = np.hypot(w.sol_x-w['dlc_hp-c_x'],w.sol_y-w['dlc_hp-c_y'])
w.to_csv(folder/'audit_locations.csv',index=False)
for title,z in [('all',w),('two confident calls within 10 px',w[w.consensus])]:
    print(title)
    print(z.groupby('role').agg(total=('trial','size'),estimated=('vs_track','count'),med=('vs_track','median'),
          p90=('vs_track',lambda a:a.quantile(.9)),within20=('vs_track',lambda a:(a<=20).sum()),raw=('vs_dlc','median')).round(2))
print(w.nlargest(6,'vs_track')[['trial','role','frame0','consensus','ab_px','vs_track','vs_dlc']].round(1))
calls = []
for k in ['pilot','audit']:
    for path in sorted((folder/k/'responses').glob('*.json')):
        d = json.loads(path.read_text())
        calls.append(dict(batch=k,job=d['job'],n=len(d['ids']),**d['settings'],**d['usage']))
c = pd.DataFrame(calls)
assert len(c)==26 and c.n.sum()==248
c.to_csv(folder/'sol_calls.csv',index=False)
print(c[['n','inputTokens','outputTokens']].sum())
