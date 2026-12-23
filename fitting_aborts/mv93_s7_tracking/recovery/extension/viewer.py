# %% Open locally in Chromium with the original VP8 packets. No preview images enter the estimator.
from video import pd,np,out
from pathlib import Path
import json

prior = out/'recovery'
dest = prior/'extension'
s = pd.read_csv(dest/'trial_index.csv').set_index('trial')
cols = ['trial','sound_ms','exit_ms','frame0','dlc_hp-c_x','dlc_hp-c_y','dlc_hp-c_score']
f = pd.read_csv(out/'all/frames.csv.gz',usecols=cols)
fields = ['trial','frame0','x','y','dx_from_reference','dy_from_reference']
p = pd.concat([pd.read_csv(prior/'expanded_paths.csv.gz',usecols=fields),pd.read_csv(dest/'review_coordinates.csv.gz',usecols=fields)])
f = f.merge(p,on=['trial','frame0'],how='left',validate='1:1')
loc = pd.read_csv(dest/'inference.csv.gz',usecols=['trial','frame0','mean_x','mean_y'])
loc = loc[loc.trial.map(s.role)=='target']
f = f.merge(loc,on=['trial','frame0'],how='left',validate='1:1')
order = cols[1:]+fields[2:]+['mean_x','mean_y']
assert order[6]=='x' and order[10]=='mean_x'
assert len(f)==423490 and f.x.notna().sum()==220488
names = {'original':'Primary track','wide_pre':'Extended pre-sound window','optical_supported':'Optical checks and exit support',
         'reverse_template':'Reverse check from five matched exits','feature':'Forward and reverse tracking','pair':'Paired image registration',
         'window':'Multiple reference and exit images','fittings':'Both outer fittings and center motion',
         'window_relative':'Pre-sound anchor and direct image checks','fittings_relative':'Both fittings confirm movement',
         'fixed_relative':'Direct match to the sound frame','rotation_relative':'Rotation-aware registration',
         'unresolved':'No continuous path retained'}
labels = {'original':'Original','first_recovery':'First recovery','new_center':'New center track','motion_only':'Movement only','unresolved':'Unresolved'}
items = []
for t,g in f.groupby('trial',sort=False):
    row = s.loc[t]
    assert (out/'all/images'/f'{t}.js').stat().st_size>1000
    peak = np.hypot(g.x-g['dlc_hp-c_x'],g.y-g['dlc_hp-c_y'])
    peak_frame = int(g.loc[peak.idxmax(),'frame0']) if peak.notna().any() else None
    status = labels[row.tier]+' · '+names[row.method]
    if row.camera_exclusion:
        status = 'Unresolved · camera timing gap'
    if row.audit_flag:
        status += ' · flagged for inspection'
    items.append(dict(trial=int(t),session=int(row.session),rt_ms=float(row.rt_ms),choice=row.choice,success=int(row.success),
                      source=row.filename,through_exit=bool(row.has_center),tier=row.tier,flag=bool(row.audit_flag),
                      short=bool(row.shortlist),status=status,peak=peak_frame,
                      start=int(row.reference_frame0),end=int(row.exit_last_frame0),
                      series=json.loads(g[order].to_json(orient='values',double_precision=4))))
template = (Path(__file__).resolve().parents[2]/'review.html').read_text()
selector = '<select id="type" aria-label="Screen"><option value="short" selected>Shortlist · 108</option><option value="all">All mapped trials</option><option value="pass">All center tracks</option><option value="original">Original tracks</option><option value="first">First recovery</option><option value="new">New center tracks</option><option value="relative">Movement only</option><option value="motion">All movement</option><option value="flag">Flagged for inspection</option><option value="fail">Unresolved</option></select>'
template = template.replace(next(x for x in template.splitlines() if x.startswith('<select id="type"')),selector)
changes = {
    'MV93 • S7 headpiece review':'MV93 • S7 trajectory audit',
    '<h1>Headpiece movement around sound onset</h1>':'<h1>Headpiece movement from sound to exit</h1>',
    '/*ALL*/false':'true',
    'pass:q.through_exit,fail:!q.through_exit,whole:q.whole_clip':"short:q.short,pass:q.through_exit,original:q.tier==='original',first:q.tier==='first_recovery',new:q.tier==='new_center',relative:q.tier==='motion_only',motion:q.tier!=='unresolved',flag:q.flag,fail:q.tier==='unresolved'",
    'Green circle</b> checked path':'Green circle</b> center track',
    'Path to frame</label></footer>':'Path to frame</label><label id="modelLabel"><input type="checkbox" id="model"> <b style="color:#9e4b83">Pink dot</b> two-model mean</label></footer>',
    '<span id="time">':'<button id="peak">Max DLC gap</button><span id="time">',
    'The green path stops at an unreliable link. Gaps stay blank. A continuous path can still follow the wrong feature.':'For movement-only trials, the yellow ring follows a visible feature. Its absolute position is uncertain. Only displacement is included in the analysis file. Unresolved trials have no retained path.',
    "el('status').textContent=reasons[r.reason]":"el('status').textContent=r.status;el('peak').disabled=r.peak==null;el('modelLabel').hidden=!r.series.some(p=>p[10]!=null)",
    "s.src='images/'":"s.src='../../all/images/'",
    'i=nearest(0);ctx.clearRect':'i=r.series.findIndex(p=>p[2]===r.start);ctx.clearRect',
    'show(nearest(0))':'show(r.series.findIndex(p=>p[2]===r.start))',
    'show(nearest(r.rt_ms))':'show(r.series.findIndex(p=>p[2]===r.end))',
    'function show(j)':"el('peak').onclick=()=>{stop();show(r.series.findIndex(p=>p[2]===r.peak))};function show(j)",
    "ctx.strokeStyle='#1cfda0'":"ctx.strokeStyle=r.tier==='motion_only'?'#ffde48':'#1cfda0'",
    "ctx.lineTo(z[3],z[4]+6);ctx.stroke()}}":"ctx.lineTo(z[3],z[4]+6);ctx.stroke()}if(el('model').checked&&z[10]!=null){ctx.fillStyle='#ff66e4';ctx.beginPath();ctx.arc(z[10],z[11],4,0,Math.PI*2);ctx.fill()}}",
    "['tracked','raw','trail']":"['tracked','raw','trail','model']",
    "el('why').textContent=z[10]==='ok'?'This frame is connected to sound.':reasons[z[10]]||z[10]":"el('why').textContent=z[6]!=null?'Distance from raw DLC '+Math.hypot(z[6]-z[3],z[7]-z[4]).toFixed(1)+' px.':r.tier==='unresolved'?'No new path retained.':'Outside the scored interval.'",
    'update(requested)':"if(requested)el('type').value='all';update(requested)",
    'Exit is the logged center-port withdrawal.':'Sound and Exit select the final camera frame at or before each event. Exit is center-port withdrawal.'
}
for key,text in changes.items():
    assert key in template,key
    template = template.replace(key,text)
(dest/'review.html').write_text(template.replace('/*RECORDS*/',json.dumps(items,allow_nan=False,separators=(',',':'))))
print('Checked',len(items),'preview sources and wrote the extension viewer')
