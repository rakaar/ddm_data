# %% Sample both levels of endpoint support. Target maximum distance from raw DLC in each path.
from video import pd,out
dest = out/'recovery'
d = pd.read_csv(dest/'optical_checks.csv')
p = pd.read_csv(dest/'optical_points.csv.gz')
q = d[~d.control & d.status.eq('complete') & (d.max_offset<=20) & d.seed.ne('provisional')].copy()
q['role'] = (q.end_support>=3).map({True:'supported',False:'weak_endpoint'})
u = q.groupby('role').sample(n=25,random_state=930709)
v = p[p.trial.isin(u.trial)]
v = v.loc[v.groupby('trial').offset.idxmax()]
a = u[['trial','role']].merge(v[['trial','frame0']],validate='1:1')
a.to_csv(dest/'audit_targets.csv',index=False)
print(a.groupby('role').size())
