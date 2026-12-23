'use strict';
const $=id=>document.getElementById(id);
const symbols={
  prev:'M15 5l-7 7 7 7',next:'M9 5l7 7-7 7',search:'M20 20l-5-5 M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0',
  magnify:'M20 20l-5-5 M17 10a7 7 0 1 1-14 0 7 7 0 0 1 14 0 M10 7v6 M7 10h6',
  chart:'M4 20h17M4 20V4m5 12V9m5 7V5m5 11v-4',activity:'M2 12h5l3-9 4 18 3-9h5',download:'M12 3v12m-5-5 5 5 5-5M4 15v5h16v-5',
  play:'M7 4l13 8-13 8Z',pause:'M7 5h3v14H7zM14 5h3v14h-3z',shuffle:'M3 6h3c5 0 6 12 12 12h3m-3-3 3 3-3 3M3 18h3q2 0 4-3m4-6q2-3 4-3h3m-3-3 3 3-3 3',
  stepBack:'M5 5v14M19 5 9 12l10 7z',step:'M19 5v14M5 5l10 7-10 7z',expand:'M3 9V4h6m6 0h6v5m0 6v5h-6m-6 0H3v-5',
  repeat:'M17 2l4 4-4 4m4-4H7a4 4 0 0 0-4 4v1m4 11-4-4 4-4m-4 4h14a4 4 0 0 0 4-4v-1',
  check:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0 M8 12l3 3 5-6',cross:'M6 6l12 12M6 18 18 6',
  error:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M9 9l6 6M9 15l6-6',
  question:'M21 12a9 9 0 1 1-18 0 9 9 0 0 1 18 0M9.6 9a2.5 2.5 0 1 1 4.1 2.2Q12 12 12 13.5M12 16h.01',
  open:'M20 12a8 8 0 1 1-16 0 8 8 0 0 1 16 0',
  keyboard:'M2 5h20v14H2zM6 9h.1M10 9h.1M14 9h.1M18 9h.1M6 12h.1M10 12h.1M14 12h.1M18 12h.1M8 15h8'
};
function icon(name){return '<svg viewBox="0 0 24 24" fill="'+(['play','pause'].includes(name)?'currentColor':'none')+'" stroke="currentColor" stroke-width="1.85" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="'+symbols[name]+'"/></svg>'}
document.querySelectorAll('[data-icon]').forEach(n=>n.outerHTML=icon(n.dataset.icon));
const grades={good:'Looks good',unsure:'Unsure',error:'Tracking error'};
const statusIcons={good:'check',unsure:'question',error:'error'};
const bands=['First peak','Second bump'], zoomLevels=[1,1.8,3];
const format=x=>x==null?'—':x.toFixed(2);
const status=id=>reviews[id]?.verdict||'';
let catalog, reviews={}, band=0, trial, frame=0, pixels=null, lut=new Uint8ClampedArray(256), currentRequest, playing=false;
let zoomIndex=0, focusX=350,focusY=250,panX=350,panY=250,token=0,drag,anim,loop=true;
const buffer=document.createElement('canvas');buffer.width=700;buffer.height=500;
const native=buffer.getContext('2d',{alpha:false}),rgba=native.createImageData(700,500);
const color=new Uint32Array(rgba.data.buffer);
const palette=new Uint32Array(256);
const clamp=(x,a,b)=>Math.max(a,Math.min(x,b));
function tone(){
  if(!trial)return;
  for(let k=0;k<256;k++){
    lut[k]=$('bright').checked?(k-trial.lo)*255/(trial.hi-trial.lo):k;
    palette[k]=(255<<24)|(lut[k]<<16)|(lut[k]<<8)|lut[k];
  }
}
function drawPanel(canvas,scale,cx,cy){
  const ctx=canvas.getContext('2d'), w=canvas.width,h=canvas.height;
  const x0=clamp(cx-w/(2*scale),0,700-w/scale), y0=clamp(cy-h/(2*scale),0,500-h/scale);
  ctx.setTransform(scale,0,0,scale,-x0*scale,-y0*scale);
  ctx.imageSmoothingEnabled=true;
  ctx.drawImage(buffer,0,0);
  const a=trial.frames[frame];
  const stroke=(c,width)=>{
    ctx.strokeStyle='rgba(0,0,0,.7)';ctx.lineWidth=(width+2.6)/scale;ctx.stroke();
    ctx.strokeStyle=c;ctx.lineWidth=width/scale;ctx.stroke()
  };
  function marker(x,y,c,r,kind){
    if(x==null)return;
    ctx.beginPath();
    if(kind==='cross'){ctx.moveTo(x-r,y);ctx.lineTo(x+r,y);ctx.moveTo(x,y-r);ctx.lineTo(x,y+r)}
    else if(kind==='square')ctx.rect(x-r,y-r,2*r,2*r);
    else ctx.arc(x,y,r,0,Math.PI*2);
    stroke(c,canvas===$('movie')?4:4.5)
  }
  if($('trail').checked&&frame>=trial.start&&frame<=trial.end){
    ctx.beginPath();ctx.lineJoin='round';
    for(let i=trial.start;i<=frame;i++)ctx.lineTo(trial.frames[i][2],trial.frames[i][3]);
    stroke('#ffe17e',3.3)
  }
  if($('sides').checked){
    marker(a[9],a[10],'#70c9ff',6,'square');
    marker(a[11],a[12],'#70c9ff',6,'square')
  }
  if($('dlc').checked)marker(a[6],a[7],'#ff873d',7,'cross');
  if($('tracked').checked&&a[2]!=null){
    marker(a[2],a[3],trial.center?'#3effba':'#f8db6d',9);
    ctx.beginPath();ctx.arc(a[2],a[3],1.3,0,2*Math.PI);
    ctx.fillStyle=trial.center?'#3effba':'#f8db6d';ctx.fill()
  }
}
function draw(){
  if(!pixels)return;
  const start=frame*350000;
  for(let p=0;p<350000;p++)color[p]=palette[pixels[start+p]];
  native.putImageData(rgba,0,0);
  drawPanel($('movie'),2*zoomLevels[zoomIndex],panX,panY);
  drawPanel($('focus'),6,focusX,focusY);
  const a=trial.frames[frame];
  $('stamp').textContent=(a[0]>0?'+':'')+a[0].toFixed(1)+' ms';
  $('phase').textContent=frame===trial.start?'Sound ref.':frame===trial.end?'Exit ref.':frame<trial.start?'Before sound':frame>trial.end?'After exit':'Tracking';
  $('scrub').value=frame;
  $('rail').style.setProperty('--at',percent(frame));
  $('frameText').textContent=(frame+1)+' / '+trial.frames.length;
  $('trackNote').textContent=a[2]==null?'Context only · outside the tracked interval':trial.center?'Headpiece center · fixed crop':'Movement only · approximate feature';
  $('trackNote').classList.toggle('relative',!trial.center);
  $('trackNote').classList.toggle('outside',a[2]==null)
}
function percent(i){
  const a=trial.frames;
  return (100*(a[i][0]-a[0][0])/(a.at(-1)[0]-a[0][0]))+'%'
}
function pause(){
  cancelAnimationFrame(anim);playing=false;
  $('play').innerHTML=icon('play');$('play').setAttribute('aria-label','Play')
}
function go(k){pause();frame=clamp(k,0,trial.frames.length-1);draw()}
function play(){
  if(!pixels)return;
  if(playing){pause();return}
  const first=$('restrict').checked?trial.start:0,lastFrame=$('restrict').checked?trial.end:trial.frames.length-1;
  if(frame<first||frame>=lastFrame)frame=first;
  playing=true;$('play').innerHTML=icon('pause');$('play').setAttribute('aria-label','Pause');
  let last=performance.now(),cursor=trial.frames[frame][0];
  const f=trial.frames;
  function tick(now){
    if(!playing)return;
    cursor+=(now-last)*Number($('speed').value);last=now;
    let prev=frame;
    while(frame<lastFrame&&cursor>=f[frame+1][0])frame++;
    if(cursor>=(f[lastFrame+1]?.[0]??f[lastFrame][0]+8.33)){
      if(!loop){pause();draw();return}
      cursor=f[first][0];frame=first
    }
    if(frame!==prev)draw();
    anim=requestAnimationFrame(tick)
  }
  draw();anim=requestAnimationFrame(tick)
}
function changeZoom(){
  zoomIndex=(zoomIndex+1)%zoomLevels.length;panX=focusX;panY=focusY;
  $('zoom').textContent=zoomLevels[zoomIndex]+'×';
  $('movie').classList.toggle('enlarged',zoomIndex>0);draw()
}
$('zoom').onclick=changeZoom;
$('movie').onpointerdown=e=>{
  if(!pixels)return;
  drag={x:e.clientX,y:e.clientY,a:panX,b:panY,moved:false};
  $('movie').setPointerCapture(e.pointerId)
};
$('movie').onpointermove=e=>{
  if(!drag||!zoomIndex)return;
  const z=zoomLevels[zoomIndex], factor=700/($('movie').getBoundingClientRect().width*z);
  if(Math.abs(e.clientX-drag.x)+Math.abs(e.clientY-drag.y)<4)return;
  drag.moved=true;
  panX=clamp(drag.a-(e.clientX-drag.x)*factor,350/z,700-350/z);
  panY=clamp(drag.b-(e.clientY-drag.y)*factor,250/z,500-250/z);draw()
};
$('movie').onpointerup=()=>{if(drag&&!drag.moved)changeZoom();drag=null};
$('movie').onpointercancel=()=>{drag=null};
$('expand').onclick=()=>document.fullscreenElement?document.exitFullscreen():$('stage').requestFullscreen();
if(!document.fullscreenEnabled)$('expand').hidden=true;
$('play').onclick=play;
$('restrict').onchange=()=>{
  if(!trial)return;
  const resume=playing;
  pause();
  if($('restrict').checked&&(frame<trial.start||frame>trial.end))go(trial.start);
  if(resume)play()
};
$('back').onclick=()=>go(frame-1);$('forward').onclick=()=>go(frame+1);
$('sound').onclick=()=>go(trial.start);$('exit').onclick=()=>go(trial.end);
$('loop').onclick=()=>{loop=!loop;$('loop').setAttribute('aria-pressed',loop)};
$('scrub').oninput=e=>go(Number(e.target.value));
for(let id of ['sides','dlc','bright','tracked','trail'])$(id).onchange=()=>{tone();draw()};

// A fixed trial draw for each band. Extra flagged cases never enter the 100-trial progress counts.
function inBand(){return catalog.trials.filter(r=>r.band===band&&!r.extra)}
function visible(){
  const view=$('filter').value;
  return catalog.trials.filter(r=>r.band===band&&(view==='extras'?r.extra:!r.extra&&(view==='all'||(view==='open'?!status(r.id):status(r.id)===view))))
}
function renderList(scroll=false){
  const group=inBand(), visibleRows=visible();
  const reviewed=catalog.trials.filter(r=>!r.extra&&status(r.id)).length;
  $('progress').textContent=reviewed+' / 200 reviewed';
  $('fill').style.width=(reviewed/2)+'%';
  $('groupStats').textContent=group.filter(r=>status(r.id)).length+' / 100 reviewed';
  const n=catalog.trials.filter(r=>r.extra&&r.band===band).length;
  $('filter').options[5].textContent='Flagged extras · '+n;
  $('trialList').replaceChildren();
  for(const item of visibleRows){
    const row=document.createElement('button'),v=status(item.id);
    row.className='item '+v;row.dataset.trial=item.id;
    row.setAttribute('aria-current',trial?.id===item.id);
    row.setAttribute('aria-label','Trial '+item.id+', '+Math.round(item.rt)+' ms, '+(grades[v]||'unreviewed'));
    row.innerHTML=icon(statusIcons[v]||'open')+'<span>'+item.id+'</span><small>'+Math.round(item.rt)+' ms</small>';
    if(!v)row.firstChild.style.color='#afbec3';
    row.onclick=()=>loadTrial(item);$('trialList').append(row)
  }
  if(!visibleRows.length)$('trialList').innerHTML='<p class="empty">No trials in this filter. Choose another filter to continue.</p>';
  const list=$('trialList'), selected=list.querySelector('[aria-current=true]');
  if(scroll&&selected){
    const a=selected.getBoundingClientRect(),b=list.getBoundingClientRect();
    if(a.top<b.top||a.bottom>b.bottom)list.scrollTop+=a.top-b.top-8;
    if(a.left<b.left||a.right>b.right)list.scrollLeft+=a.left-b.left-8
  }
  for(const id of ['random','prev','next'])$(id).disabled=visibleRows.length===0;
  $('footnote').textContent=$('filter').value==='extras'?'Flagged extras are separate from the 200 random trials.':'Random sample · 100 of '+(band===0?'4,651':'2,371')+' trials · '+(band===0?'0–200':'over 200–350')+' ms RT';
  document.querySelectorAll('.peak').forEach(el=>el.setAttribute('aria-pressed',Number(el.dataset.peak)===band));
  document.body.dataset.band=band
}
function randomTrial(){
  const options=visible();
  let pool=options.filter(r=>r!==trial&&!status(r.id));
  if(!pool.length)pool=options.filter(r=>r!==trial);
  if(!pool.length)pool=options;
  if(pool.length)loadTrial(pool[Math.floor(Math.random()*pool.length)])
}
function advance(step){
  const rows=visible();if(!rows.length)return;
  const n=rows.indexOf(trial);
  if(n<0){
    const rest=rows.filter(q=>step>0?q.order>trial.order:q.order<trial.order);
    return loadTrial(step>0?rest[0]||rows[0]:rest.at(-1)||rows.at(-1))
  }
  loadTrial(rows[(n+step+rows.length)%rows.length])
}
$('random').onclick=randomTrial;
$('prev').onclick=()=>advance(-1);$('next').onclick=()=>advance(1);
$('filter').onchange=()=>{const rows=visible();if(rows.length&&!rows.includes(trial))loadTrial(rows[0]);else renderList(true)};
const lastTrial=[null,null];
document.querySelectorAll('.peak').forEach(b=>b.onclick=()=>{
  band=Number(b.dataset.peak);$('filter').value='all';
  loadTrial(lastTrial[band]||inBand()[0])
});
$('searchButton').onclick=()=>{$('searchBox').hidden=!$('searchBox').hidden;$('message').hidden=true;if(!$('searchBox').hidden)$('jump').focus()};
$('searchBox').onsubmit=e=>{
  e.preventDefault();
  const found=catalog.trials.find(r=>r.id===Number($('jump').value));
  $('message').hidden=!!found;
  if(!found){$('message').textContent='Trial outside this review.';return}
  $('filter').value=found.extra?'extras':'all';loadTrial(found);$('jump').blur()
};
async function loadTrial(r){
  if(!r)return;
  pause();currentRequest?.abort();currentRequest=new AbortController();
  const serial=++token;
  trial=r;band=r.band;if(!r.extra)lastTrial[band]=r;
  pixels=null;frame=r.start;panX=focusX=r.frames[r.start][2];panY=focusY=r.frames[r.start][3];
  history.replaceState(null,'','#'+r.id);
  $('loading').textContent='Loading clip…';$('loading').hidden=false;
  const detail=$('focus').getContext('2d');
  detail.resetTransform();detail.clearRect(0,0,660,346);
  $('trackNote').textContent='Loading detail…';
  $('trialTitle').textContent='Trial '+r.id;
  $('rt').textContent='RT '+r.rt.toFixed(1)+' ms';
  $('session').textContent='Session '+r.session+'  ·  '+r.date+'  ·  '+(r.extra?'Flagged extra':bands[band]);
  $('labelCenter').textContent=r.center?'Center':'Feature';
  $('sides').disabled=r.frames[r.start][9]==null&&r.frames[r.start][11]==null;
  $('scrub').max=r.frames.length-1;
  $('rail').style.setProperty('--start',percent(r.start));$('rail').style.setProperty('--end',percent(r.end));
  $('rail').classList.toggle('short',parseFloat(percent(r.end))-parseFloat(percent(r.start))<15);
  renderList(true);renderGrade();
  $('play').disabled=true;
  try{
    const res=await fetch('/clips/'+r.id+'.gray',{signal:currentRequest.signal});
    if(!res.ok)throw Error('Missing clip');
    const data=new Uint8Array(await res.arrayBuffer());
    if(token!==serial)return;
    if(data.length!==r.frames.length*350000)throw Error('Incomplete clip');
    for(let j=350000;j<data.length;j++)data[j]+=data[j-350000];
    pixels=data;tone();draw();
    $('loading').hidden=true;$('play').disabled=false
  }catch(e){
    if(e.name!=='AbortError'&&serial===token)$('loading').textContent='Cannot load clip. Reselect this trial to retry.'
  }
}

// Serialize edits per trial and keep drafts in the browser until Lavos confirms each change.
const pending=new Set(),busy=new Set(),failed=new Map(),timers=new Map();
const draftKey=id=>'mv93-review-v1-'+id;
function showSaved(){
  const id=trial.id, failedMessage=failed.get(id);
  $('saveState').textContent=failedMessage||(pending.has(id)||busy.has(id)?'Saving…':reviews[id]?.version?'Saved':'');
  $('saveState').classList.toggle('bad',!!failedMessage)
}
function renderGrade(){
  const item=reviews[trial.id]||{};
  $('note').value=item.note||'';
  document.querySelectorAll('[data-grade]').forEach(b=>b.setAttribute('aria-pressed',status(trial.id)===b.dataset.grade));
  $('clear').hidden=!item.verdict;
  const marked=Number.isInteger(item.frame)&&item.frame>=0;
  $('marked').hidden=!marked;
  $('marked').textContent=marked?'Frame '+(item.frame+1):'';
  $('mark').textContent=marked?'Unmark':'Mark frame';
  showSaved()
}
async function save(id){
  if(busy.has(id)||!pending.has(id))return;
  busy.add(id);pending.delete(id);
  const record=reviews[id];
  try{
    const reply=await fetch('/reviews',{method:'POST',headers:{'Content-Type':'application/json'},
      body:JSON.stringify({id,verdict:record.verdict,note:record.note,frame:record.frame,version:record.version}),keepalive:true});
    if(!reply.ok)throw Error(reply.status===409?'Conflict · reload':'Save failed');
    const saved=await reply.json();
    Object.assign(reviews[id],saved);
    if(pending.has(id))localStorage.setItem(draftKey(id),JSON.stringify(reviews[id]));
    else localStorage.removeItem(draftKey(id));
    failed.delete(id)
  }catch(e){
    failed.set(id,e.message==='Conflict · reload'?e.message:'Offline · retry');
    if(failed.get(id)==='Offline · retry'){
      pending.add(id);timers.set(id,setTimeout(()=>save(id),4000))
    }
  }finally{
    busy.delete(id);
    if(pending.has(id)&&!failed.has(id))save(id);
    if(trial.id===id)showSaved()
  }
}
function edit(update,delay=0){
  const id=trial.id;
  reviews[id]={verdict:'',frame:-1,note:'',version:0,...reviews[id],...update};
  localStorage.setItem(draftKey(id),JSON.stringify(reviews[id]));
  pending.add(id);clearTimeout(timers.get(id));
  if('verdict' in update)renderList();
  if(!('note' in update))renderGrade();
  showSaved();
  if(delay)timers.set(id,setTimeout(()=>save(id),delay));else save(id)
}
window.addEventListener('pagehide',()=>{for(const t of pending)save(t)});
$('note').oninput=()=>edit({note:$('note').value},400);
$('note').onchange=()=>save(trial.id);
$('mark').onclick=()=>edit({frame:reviews[trial.id]?.frame>=0?-1:frame});
$('marked').onclick=()=>go(reviews[trial.id].frame);
$('clear').onclick=()=>edit({verdict:''});
document.querySelectorAll('[data-grade]').forEach(b=>b.onclick=()=>edit({verdict:b.dataset.grade}));
$('export').onclick=()=>{
  const header=['trial','session','date','group','rt_ms','sample','order','review','note','marked_frame0','marked_sound_ms','center','method','audit_flag','raw_clean','raw_jitter','final_jitter','choice','correct','saved_utc'];
  const rows=catalog.trials.map(t=>{
    const v=reviews[t.id]||{},p=t.frames[v.frame]||[];
    let note=v.note||'';
    if(/^\s*[=+@-]/.test(note))note="'"+note;
    return [t.id,t.session,t.date,bands[t.band],t.rt,t.extra?'flagged_extra':'random',t.order,v.verdict,note,p[1],p[0],t.center,t.method,t.flag,t.rawPass,t.rawJitter,t.jitter,t.choice,t.success===1,v.edited]
  });
  const csv=[header,...rows].map(row=>row.map(x=>'"'+String(x??'').replaceAll('"','""')+'"').join(',')).join('\r\n');
  const a=document.createElement('a');
  a.href=URL.createObjectURL(new Blob(['\ufeff',csv],{type:'text/csv;charset=utf-8'}));
  a.download='MV93_S7_tracking_review.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000)
};

function modal(title,html){
  pause();$('dialogTitle').textContent=title;$('content').innerHTML=html;$('dialog').showModal()
}
$('close').onclick=()=>$('dialog').close();
$('dialog').onclick=e=>{if(e.target===$('dialog')&&e.clientX<$('dialog').getBoundingClientRect().left)$('dialog').close()};
$('quality').onclick=()=>{
  const [q,first,second]=['retained','0–200','>200–350'].map(name=>catalog.summary.find(row=>row.group===name));
  const show=n=>n.toLocaleString('en-US');
  const groupLine=(label,r)=>'<tr><td>'+label+'</td><td>'+show(r.n)+'</td><td>'+show(r.raw_clean)+'</td><td>'+format(r.median_raw_jitter)+'</td><td>'+format(r.median_final_jitter)+'</td></tr>';
  const human=[0,1].map(number=>{
    const group=catalog.trials.filter(r=>!r.extra&&r.band===number);
    const counts=['good','unsure','error'].map(v=>group.filter(r=>status(r.id)===v).length);
    return '<tr><td>'+bands[number]+'</td>'+counts.map(n=>'<td>'+n+'</td>').join('')+'<td>'+group.filter(r=>!status(r.id)).length+'</td></tr>'
  }).join('');
  modal('Quality checks','<h3>Your random sample</h3><table><tr><th>RT group</th><th>Good</th><th>Unsure</th><th>Error</th><th>Open</th></tr>'+human+'</table>'+
    '<p>Each group contains 100 random trials from 27 sessions with continuous center-region tracking. Six second-bump trials support movement only. The draw used no confidence filter. The CSV marks 24 additional flagged trials separately.</p>'+
    '<h3>Automated checks on retained movement</h3><table><tr><th>RT (ms)</th><th>Trials</th><th>Raw pass</th><th>Raw jitter</th><th>Final jitter</th></tr>'+
    groupLine('0–200',first)+groupLine('&gt;200–350',second)+groupLine('All 0–600',q)+'</table>'+
    '<p>Hagar’s example selector was applied to the raw DLC headpiece center, from the sound reference to exit. It requires a 20 px image margin, every step below 40 px and a score under 0.6 on at most 10% of frames. The original code scores nose tracks in a different window.</p>'+
    '<p>Jitter is the median across trials of mean second differences in pixels per frame². Only paired tracks with at least five frames enter that comparison ('+show(q.paired_jitter_n)+' across all RTs). The final trajectories have no equivalent DLC likelihood.</p>'+
    '<p class="key">Lower jitter measures consistency. Use the video to check whether the marker stays attached to the same physical feature.</p>')
};
$('info').onclick=()=>{
  const t=trial,p=t.frames[frame];
  const rows=[['Camera frame',p[1]],['Relative to sound',p[0].toFixed(2)+' ms'],['Relative to exit',(p[0]-t.rt).toFixed(2)+' ms'],
    ['Horizontal displacement',p[4]==null?'—':format(p[4])+' px'],['Vertical displacement',p[5]==null?'—':format(p[5])+' px'],
    ['Raw center score',format(p[8])],['Track type',t.center?'Center':'Movement only'],['Tracking method',t.method.replaceAll('_',' ')],
    ['Quality flag',t.flag?'Yes':'No'],['Raw example screen',t.rawPass?'Pass':'Outside criteria'],['Frames under 0.6',(t.low*100).toFixed(1)+'%'],
    ['Jitter · raw / final',format(t.rawJitter)+' / '+format(t.jitter)],['Choice',t.choice+' · '+(t.success===1?'correct':'incorrect')]];
  modal('Trial '+t.id+' · diagnostics','<dl>'+rows.map(([key,val])=>'<dt>'+key+'</dt><dd>'+val+'</dd>').join('')+'</dl><p>Displacement is in camera pixels from the sound reference. Positive values point right and down. Jitter needs at least five frames. Raw scores describe DLC alone.</p>')
};
$('help').onclick=()=>modal('Review guide',
  '<p>Pick a band, then select a trial or use Random trial. The shuffle button favors unreviewed clips from the active list. The RT bands are approximate windows around the peaks, not behavioral labels.</p>'+
  '<h3>What to watch</h3><p>Follow the marker on the headpiece, especially when the cable crosses it. Look for slipping, freezing, jumps or following the cable. Use Unsure if the feature is hidden. Judge movement-only clips by whether the same visible feature is followed.</p>'+
  '<p>The green ring is a center estimate. Yellow marks an approximate feature or its trail. Orange crosses show raw DLC, and blue boxes show available outer fittings. The detail crop stays fixed at the sound reference so movement remains visible.</p>'+
  '<p>The camera frames are lossless. Contrast changes display brightness only. Sound and Exit select the last frame at or before scheduled sound and behavioral center-port withdrawal. Play tracked only skips about 100 ms of context on either side. The final track ends at Exit. Raw DLC is available throughout.</p>'+
  '<h3>Keyboard and mouse</h3><p>Space plays or pauses. ← and → step one frame. A and D change trial. S goes to sound, E goes to exit, R shuffles. Click to zoom and drag to pan. Keys 1, 2 and 3 set Good, Unsure and Tracking error.</p>'+
  '<p>Ratings and notes save to Lavos. Mark frame stores a single location. The CSV records the camera frame and time relative to sound. Review decisions leave the tracking files unchanged.</p>');
document.addEventListener('keydown',e=>{
  if(!trial||$('dialog').open||e.altKey||e.ctrlKey||e.metaKey||['INPUT','TEXTAREA','SELECT'].includes(e.target.tagName)&&e.target!==$('scrub'))return;
  const actions={' ':play,arrowleft:()=>go(frame-1),arrowright:()=>go(frame+1),s:()=>go(trial.start),e:()=>go(trial.end),r:randomTrial,a:()=>advance(-1),d:()=>advance(1),'1':()=>edit({verdict:'good'}),'2':()=>edit({verdict:'unsure'}),'3':()=>edit({verdict:'error'})};
  const action=actions[e.key.toLowerCase()];if(action){e.preventDefault();action()}
});
async function start(){
  const responses=await Promise.all([fetch('/catalog.json'),fetch('/reviews')]);
  if(!responses.every(r=>r.ok))throw Error('Cannot open trial library');
  [catalog,reviews]=await Promise.all(responses.map(r=>r.json()));
  for(const item of catalog.trials){
    const pendingDraft=localStorage.getItem(draftKey(item.id));
    if(pendingDraft){
      const draft=JSON.parse(pendingDraft);
      if(draft.version===(reviews[item.id]?.version||0)){
        reviews[item.id]=draft;pending.add(item.id)
      }
    }
  }
  const freq=catalog.histogram,top=Math.max(...freq);
  document.querySelectorAll('.peak svg').forEach((el,k)=>{
    el.innerHTML=freq.map((n,j)=>{
      const h=40*n/top;
      const active=k?j>=20&&j<35:j<20;
      return '<rect width="1.85" height="'+h+'" x="'+j*2+'" y="'+(43-h)+'" fill="'+(active?(k?'#8561c4':'#0a9083'):'#bfcdd0')+'"/>'
    }).join('')
  });
  const requested=catalog.trials.find(t=>t.id===Number(location.hash.slice(1)))||catalog.trials.find(t=>!t.extra&&!status(t.id))||catalog.trials[0];
  $('startMessage').hidden=true;$('layout').hidden=false;
  if(requested.extra)$('filter').value='extras';
  await loadTrial(requested);
  for(const id of pending)save(id)
}
start().catch(e=>{$('startMessage').hidden=false;$('startMessage').textContent='Unable to load the review. Refresh to retry. '+e.message});
