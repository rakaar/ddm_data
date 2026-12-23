# %% Review the 275 targets with individually selectable landmarks and no connection across segment breaks.
from video import pd,np,out
from pathlib import Path
import json
dest=out/'recovery'/'extension'/'final_pass'
s=pd.read_csv(dest/'decisions_275.csv').set_index('trial')
cols=['trial','sound_ms','exit_ms','frame0','dlc_hp-c_x','dlc_hp-c_y','dlc_hp-c_score']
f=pd.read_csv(out/'all/frames.csv.gz',usecols=cols)
f=f[f.trial.isin(s.index)]
paths={}
for name,filename in [('Center region','review_coordinates.csv.gz'),('Right fitting','right_fitting_paths.csv.gz'),
                      ('Left fitting','left_fitting_paths.csv.gz'),('Close-up','zoom_paths.csv')]:
    p=pd.read_csv(dest/filename)
    for t,g in p[p.trial.isin(s.index)].groupby('trial'):
        label=name if name!='Close-up' else name+' · '+g.feature.iloc[0].replace('_',' ')
        track=g[['frame0','x','y','dx_from_reference','dy_from_reference']].copy()
        track['origin']=g.frame0.min()
        paths.setdefault(t,{})[label]=track
u=pd.read_csv(dest/'partial_paths.csv.gz')
for (t,feature),g in u.groupby(['trial','feature']):
    label='Segments · '+feature.replace('_',' ')
    paths.setdefault(t,{})[label]=g[['frame0','x','y','segment_dx','segment_dy','segment_start_frame0']]
items=[]
titles={'motion_only':'Center-region displacement','outer_only':'Outer fitting only','zoom_only':'Visually selected feature',
        'camera_gap':'Partial · camera gap','interrupted':'Partial · alternating occlusion'}
for t,g in f.groupby('trial',sort=False):
    row=s.loc[t]
    assert (out/'all/images'/f'{t}.js').stat().st_size>1000
    tracks={}
    for name,p in paths[t].items():
        v=p.set_index('frame0').reindex(g.frame0)
        tracks[name]=json.loads(v.to_json(orient='values',double_precision=4))
    status=titles[row.coverage]
    if row.audit_flag:status+=' · flagged for inspection'
    if t==30675:status+=' · cap silhouette'
    items.append(dict(trial=int(t),session=int(row.session),rt_ms=float(row.rt_ms),choice=row.choice,success=int(row.success),
                      source=row.filename,through_exit=bool(row.full_feature),tier=row.coverage,flag=bool(row.audit_flag),
                      status=status,tracks=tracks,start=int(row.reference_frame0),end=int(row.exit_last_frame0),
                      series=json.loads(g[cols[1:]].to_json(orient='values',double_precision=4))))
template=(Path(__file__).resolve().parents[3]/'review.html').read_text()
selector='<select id="type" aria-label="Screen"><option value="all">All 275 trials</option><option value="central">Center-region movement</option><option value="side">Outer fitting only</option><option value="zoom">Close-up only</option><option value="partial">Partial only</option><option value="flag">Flagged movement</option></select>'
template=template.replace(next(x for x in template.splitlines() if x.startswith('<select id="type"')),selector)
changes={
    'MV93 • S7 headpiece review':'MV93 • S7 recovery review',
    '<h1>Headpiece movement around sound onset</h1>':'<h1>Tracking review for the final 275 trials</h1>',
    '/*ALL*/false':'true',
    'pass:q.through_exit,fail:!q.through_exit,whole:q.whole_clip':"central:q.tier==='motion_only',side:q.tier==='outer_only',zoom:q.tier==='zoom_only',partial:!q.through_exit,flag:q.flag",
    'Green circle</b> checked path':'Green circle</b> selected feature',
    'raw DLC</label>':'raw DLC center</label>',
    '<div id="status"></div>':'<div id="status"></div><select id="feature" aria-label="Displayed landmark" style="margin:10px 0;width:100%"></select>',
    'Movement from the last frame at or before sound':'<span id="origin"></span>',
    'The green path stops at an unreliable link. Gaps stay blank. A continuous path can still follow the wrong feature.':'Positions of the selected feature are for visual review. Outer fittings can move differently from the center. Separate segments each start at zero.',
    "el('status').textContent=reasons[r.reason]":"""el('status').textContent=r.status;el('feature').replaceChildren(...Object.keys(r.tracks).map(k=>new Option(k,k)));setFeature()""",
    "s.src='images/'":"s.src='../../../all/images/'",
    'i=nearest(0);ctx.clearRect':'i=r.series.findIndex(p=>p[2]===r.start);ctx.clearRect',
    'show(nearest(0))':'show(r.series.findIndex(p=>p[2]===r.start))',
    'show(nearest(r.rt_ms))':'show(r.series.findIndex(p=>p[2]===r.end))',
    'function show(j)':"""function setFeature(){
      const key=el('feature').value, tracks=r.tracks[key]
      r.series=r.series.map((p,j)=>p.slice(0,6).concat(tracks[j]))
      el('origin').textContent=key.startsWith('Segments')?'Movement from each segment start':'Movement from the sound reference frame'
    }
    el('feature').onchange=()=>{stop();setFeature();draw()}
    function show(j)""",
    'if(p[6]!=null)ctx.lineTo(p[6],p[7])':"if(p[6]!=null){if(!j||r.series[j-1][10]!==p[10])ctx.moveTo(p[6],p[7]);else ctx.lineTo(p[6],p[7])}",
    'for(let p of r.series)if(p[k]!=null)line.lineTo(X(p[0]),Y(p[k]))':"for(let [j,p] of r.series.entries())if(p[k]!=null){if(!j||r.series[j-1][10]!==p[10])line.moveTo(X(p[0]),Y(p[k]));else line.lineTo(X(p[0]),Y(p[k]))}",
    "el('why').textContent=z[10]==='ok'?'This frame is connected to sound.':reasons[z[10]]||z[10]":"el('why').textContent=z[6]==null?'No selected track on this frame.':z[10]===r.start?'Measured from the sound reference.':'Measured from camera frame '+z[10]+'.'",
    'No such trial in this S7 selection.':'Trial outside this 275-trial review.',
    'Exit is the logged center-port withdrawal.':'Sound and Exit select the final recorded frame at or before the event. In trial 19768 the last available frame is 43 ms before exit.'
}
for key,text in changes.items():
    assert key in template,key
    template=template.replace(key,text)
(dest/'review.html').write_text(template.replace('/*RECORDS*/',json.dumps(items,allow_nan=False,separators=(',',':'))))
print('Checked',len(items),'preview sources and wrote the final-pass viewer')
