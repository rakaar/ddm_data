# %% Score blind localizations. Keep both readings and all abstentions.
from video import np,pd,out
import sys,json
folder = out/'recovery'/sys.argv[1]
plan = pd.read_csv(folder/'plan.csv')
data = []
for j,g in plan.groupby('job'):
    response = folder/'responses'/(j+'.json')
    result = json.loads(response.read_text())
    assert result['settings']['model']=='gpt-6.2-sol' and result['settings']['reasoningEffort']=='high'
    assert set(result['items'])<={'userMessage','agentMessage','reasoning'}
    text = result['messages'][-1]
    obs = json.loads(text[text.index('['):text.rindex(']')+1])
    assert [r['id'] for r in obs]==list(g.panel)
    for r in obs:
        x,y = r['xy'] if r['xy'] is not None else (np.nan,np.nan)
        assert isinstance(r['uncertain'],bool)
        data.append(dict(job=j,panel=r['id'],x=x,y=y,uncertain=r['uncertain']))
d = plan.merge(pd.DataFrame(data),on=['job','panel'],validate='1:1').merge(pd.read_csv(folder/'boxes.csv'),on=['job','panel','uid'],validate='1:1')
d['ok'] = ~d.uncertain & d.x.between(d.x0,d.x0+d.w-1) & d.y.between(d.y0,d.y0+d.h-1)
d.to_csv(folder/'readings.csv',index=False)
a,b = [d[d.view==v].set_index('uid') for v in ['A','B']]
r = a[['trial','frame0','role']].copy()
for c in ['x','y']:
    r['sol_'+c] = (a[c]+b[c])/2
r['ab_px'] = np.hypot(a.x-b.x,a.y-b.y)
r['both_clear'] = a.ok & b.ok
r['consensus'] = r.both_clear & (r.ab_px<=10)
h = pd.read_csv(out.parent/'MV93_sol_eval/human_controls.csv').set_index('uid')
r['human_px'] = np.hypot(r.sol_x-h['hp-c_x'],r.sol_y-h['hp-c_y'])
r.to_csv(folder/'consensus.csv')
print(r.groupby('role').agg(total=('consensus','size'),clear=('both_clear','sum'),consensus=('consensus','sum'),median_ab=('ab_px','median')))
for kind,q in [('all',r[r.role=='control']),('accepted',r[(r.role=='control')&r.consensus])]:
    if len(q):
        print(kind,len(q),'within 10/20 px:',sum(q.human_px<=10),sum(q.human_px<=20),'human error median, p90, max:',q.human_px.quantile([.5,.9,1]).round(2).tolist())
