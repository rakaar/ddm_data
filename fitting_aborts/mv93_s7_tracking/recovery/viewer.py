# %% Reuse the primary local preview images, with candidate positions strictly inside the measured interval.
from video import pd,out,np
from pathlib import Path
import json
folder = out/'recovery'
source = Path(__file__).resolve().parents[1]
s = pd.read_csv(folder/'trial_decisions.csv').set_index('trial')
cols = ['trial','sound_ms','exit_ms','frame0','dlc_hp-c_x','dlc_hp-c_y','dlc_hp-c_score','pair_reason','step_error_px']
f = pd.read_csv(out/'all/frames.csv.gz',usecols=cols)
f = f[f.trial.isin(s.index)]
paths = pd.concat([pd.read_csv(folder/(k+'_paths.csv.gz')) for k in ('recovered','review_only')])
loc = ['x','y','dx_from_reference','dy_from_reference']
f = f.merge(paths[['trial','frame0']+loc],on=['trial','frame0'],how='left',validate='1:1')
f['path_reason'] = np.where(f.x.notna(),'ok','outside')
f.loc[f.trial.map(s.tier)=='unresolved','path_reason'] = 'unresolved'
order = cols[1:7]+loc+['path_reason','pair_reason','step_error_px']
assert order[6]=='x' and order[10]=='path_reason'
items = []
audits = pd.read_csv(folder/'audit_locations.csv').set_index('trial')[['frame0','sol_x','sol_y','vs_track','consensus']].to_dict('index')
ends = pd.read_csv(folder/'exit_appearance.csv')
flags = set(pd.read_csv(folder/'review_flags.csv').trial)
extra = set(ends[ends.extra_support & ends.tier.eq('review_only')].trial)
names = {'wide_pre':'Recovered · longer pre-sound window','optical_supported':'Recovered · two motion checks and exit support',
         'limited_exit_support':'Review only · limited evidence near exit','no_verified_reference':'Unresolved · no reliable starting point',
         'dlc_offset':'Unresolved · tracked center diverges from DLC','drift':'Unresolved · accumulated drift',
         'gap':'Unresolved · camera timing gap','patch':'Unresolved · poor patch match','lk':'Unresolved · motion checks disagree'}
anchors = {'base':'five-frame reference','wide':'extended reference','image_pre':'pre-sound image motion',
           'template':'five similar trials','provisional':'unconfirmed reference','unavailable':'no reference'}
for t,g in f.groupby('trial',sort=False):
    row = s.loc[t]
    assert (out/'all/images'/f'{t}.js').stat().st_size>1000
    items.append(dict(trial=int(t),session=int(row.session),rt_ms=float(row.rt_ms),choice=row.choice,success=int(row.success),
                      source=row.filename,through_exit=row.tier=='recovered',reason=row.original_reason,tier=row.tier,
                      audit=audits.get(t),extra=t in extra,flag=t in flags,decision=row.decision,status=names[row.decision],anchor=anchors[row.seed],
                      start=int(row.reference_frame0),end=int(row.exit_last_frame0),
                      series=json.loads(g[order].to_json(orient='values',double_precision=4))))
template = (source/'review.html').read_text()
selector = '<select id="type" aria-label="Screen"><option value="all">All original exclusions</option><option value="pass" selected>Recovered</option><option value="wide">Longer pre-sound window</option><option value="optical">Two motion checks</option><option value="weak">Review only</option><option value="supported">Review only · similar exits</option><option value="audit">Sol audit</option><option value="flag">All flagged trials</option><option value="conflict">Sol gap over 20 px</option><option value="fail">Unresolved</option></select>'
template = template.replace(next(x for x in template.splitlines() if x.startswith('<select id="type"')),selector)
changes = {
    '<span id="time">':'<button id="audit" hidden>Sol frame</button><span id="time">',
    "el('scrub').max=r.series.length-1":"el('audit').hidden=!r.audit;if(r.flag)el('status').textContent+=r.audit?' · check Sol frame':' · check exit template disagreement';if(r.extra)el('status').textContent+=' · similar exits found';el('scrub').max=r.series.length-1",
    'if(full||img.complete)paint();':"if(r.audit && z[2]===r.audit.frame0){ctx.strokeStyle='#ff64df';ctx.strokeRect(r.audit.sol_x-8,r.audit.sol_y-8,16,16)}};if(full||img.complete)paint();",
    'function show(j)':"el('audit').onclick=()=>{stop();show(r.series.findIndex(p=>p[2]===r.audit.frame0))};function show(j)",
    'const X=t=>':"if(r.audit && z[2]===r.audit.frame0)el('why').textContent+=' Pink square = mean of two Sol estimates, '+r.audit.vs_track.toFixed(1)+' px from path. '+(r.audit.consensus?'Both agreed and reported confidence.':'Treat this mark as uncertain.');const X=t=>",
    'ctx.lineTo(z[3],z[4]+6);ctx.stroke()}}':'ctx.lineTo(z[3],z[4]+6);ctx.stroke()}',

    'MV93 • S7 headpiece review':'MV93 • S7 recovery review',
    '<h1>Headpiece movement around sound onset</h1>':'<h1>Review of initially excluded trials</h1>',
    '/*ALL*/false':'true',
    'pass:q.through_exit,fail:!q.through_exit,whole:q.whole_clip':"pass:q.through_exit,wide:q.decision==='wide_pre',optical:q.decision==='optical_supported',weak:q.tier==='review_only',supported:q.extra,audit:!!q.audit,flag:q.flag,conflict:q.audit?.vs_track>20,fail:q.tier==='unresolved'",
    'No such trial in this S7 selection.':'Only the original 2,305 exclusions appear here.',
    'Green circle</b> checked path':'Green circle</b> candidate path',
    'The green path stops at an unreliable link. Gaps stay blank. A continuous path can still follow the wrong feature.':'Only the reference through the final pre-exit frame is scored. Review-only paths are excluded from recovered counts. The same wrong feature can pass multiple checks.',
    "el('status').textContent=reasons[r.reason]":"el('status').textContent=r.status;el('detail').textContent+=' · '+r.anchor+' · Original exclusion — '+reasons[r.reason]",
    'const reasons={':"const reasons={outside:'Outside the scored interval.',unresolved:'No new path retained.',",
    "s.src='images/'":"s.src='../all/images/'",
    'i=nearest(0);ctx.clearRect':'i=r.series.findIndex(p=>p[2]===r.start);ctx.clearRect',
    'show(nearest(0))':'show(r.series.findIndex(p=>p[2]===r.start))',
    'show(nearest(r.rt_ms))':'show(r.series.findIndex(p=>p[2]===r.end))',
    'update(requested)':"if(requested)el('type').value='all';update(requested)",
    'Exit is the logged center-port withdrawal.':'Sound and Exit select the last frame at or before each event. Exit is center-port withdrawal.'
}
for key,text in changes.items():
    assert key in template,key
    template = template.replace(key,text)
(folder/'review.html').write_text(template.replace('/*RECORDS*/',json.dumps(items,allow_nan=False,separators=(',',':'))))
print('Checked',len(items),'preview sources and wrote the recovery viewer')
