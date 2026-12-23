# %% Render only the two random samples. Freeze the crop and the contrast within each trial.
import csv, gzip, hashlib, json, os, subprocess
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import Circle
from matplotlib.colors import PowerNorm

site = Path(os.environ['MV93_RUN'])/'peak_review'
dest = site/'drive_review_20261222'
ffmpeg = os.environ.get('FFMPEG','ffmpeg')
(dest/'clips').mkdir(exist_ok=True,parents=True)
targets = [t for t in json.loads((site/'public/catalog.json').read_text())['trials'] if not t['extra']]
with (site/'reports/sample.csv').open() as stream:
    sample = [r for r in csv.DictReader(stream) if r['sample']=='random']
assert [t['id'] for t in targets]==[int(r['trial']) for r in sample]
assert len(set(t['id'] for t in targets))==200 and sum(t['band'] for t in targets)==100
assert sum(t['center'] for t in targets)==194
pilot = [25856,28787,35172]
targets.sort(key=lambda t: pilot.index(t['id']) if t['id'] in pilot else 3)
workers = 8

# %% Native coordinates use integer pixel centers. Each panel spans 200 by 120 camera pixels.
def render(t):
    trial=t['id']
    data=gzip.decompress((site/f'public/clips/{trial}.gray').read_bytes())
    frames=np.frombuffer(data,np.uint8).reshape(-1,500,700).cumsum(axis=0,dtype=np.uint8)
    assert hashlib.sha256(frames.tobytes()).hexdigest()==t['digest']
    times=t['frames'][t['start']:t['end']+1]
    n=len(times)
    assert all(a[1]==times[0][1]+i for i,a in enumerate(times))
    x0=int(np.clip(int(times[0][2])-100,0,500))
    y0=int(np.clip(int(times[0][3])-73,0,380))
    assert all(7<=a[2]-x0<193 and 7<=a[3]-y0<113 for a in times)
    crop=frames[t['start']:t['end']+1,y0:y0+120,x0:x0+200]
    low,high=np.percentile(crop,[.1,99.9])
    assert high>low
    group=['first_peak','second_bump'][t['band']]
    name=f"MV93_S7_{group}_{t['order']:03d}_trial_{trial}.mp4"
    out=dest/'clips'/name
    tmp=dest/(name+'.partial.mp4')
    fig=Figure(figsize=(16.40001,6.80001),dpi=100,facecolor='#0e1a20')
    canvas=FigureCanvasAgg(fig)
    fig.text(.019,.923,f'MV93    /    Trial {trial}     ·     RT {t["rt"]:.1f} ms',color='white',fontsize=21,weight='bold')
    stamp=fig.text(.98,.923,'',color='#90efd6',fontsize=19,ha='right',weight='bold')
    plots=[]
    accent='#31fdba' if t['center'] else '#ffda67'
    label='Final headpiece estimate' if t['center'] else 'Movement only  ·  Approximate feature'
    for k,(x,title) in enumerate([(14,'Unmarked camera view'),(826,label)]):
        ax=fig.add_axes([x/1640,77/680,800/1640,480/680])
        ax.set_axis_off()
        fig.text((x+4)/1640,.842,title,color=['#d5e0e4',accent][k],fontsize=17,weight='bold')
        plots.append(ax.imshow(crop[0],cmap='gray',norm=PowerNorm(.68,vmin=low,vmax=high,clip=True),interpolation='bilinear'))
    rings=[ax.add_patch(Circle((0,0),6.6,fill=False,color=c,linewidth=width)) for c,width in [('#0c1a21',3.3),(accent,1.8)]]
    fig.text(.019,.046,'Fixed crop   ·   Local contrast   ·   15× slower   ·   Sound reference to center-port exit',fontsize=15,color='#b5c7cd')
    counter=fig.text(.98,.046,'',color='#d5e0e4',fontsize=15,ha='right')
    # One presentation per frame, three replays. Show very short trials for at least three seconds.
    repeats=max(3,(24+n-1)//n)
    command=[ffmpeg,'-hide_banner','-loglevel','error','-xerror','-y','-f','rawvideo','-vcodec','rawvideo','-pix_fmt','rgba',
        '-s','1640x680','-framerate','8','-i','-','-filter_threads','1','-c:v','libx264','-threads','2','-preset','veryfast',
        '-crf','15','-pix_fmt','yuv420p','-movflags','+faststart',str(tmp)]
    with subprocess.Popen(command,stdin=subprocess.PIPE) as proc:
        for rep in range(repeats):
            for j,a in enumerate(times):
                for im in plots:im.set_data(crop[j])
                for ring in rings:ring.center=(a[2]-x0,a[3]-y0)
                stamp.set_text(f'{a[0]:+.1f} ms from sound')
                counter.set_text(f'Frame {j+1} / {n}     ·     Replay {rep+1} / {repeats}')
                canvas.draw()
                assert canvas.buffer_rgba().nbytes==1640*680*4
                proc.stdin.write(canvas.buffer_rgba())
        proc.stdin.close()
        assert proc.wait()==0
    decoded=subprocess.check_output([ffmpeg,'-v','error','-xerror','-threads','1','-i',str(tmp),'-progress','pipe:1','-f','null','-'],text=True)
    count=int([l.split('=')[1] for l in decoded.splitlines() if l.startswith('frame=')][-1])
    assert count==n*repeats
    tmp.replace(out)
    return dict(name=name,trial=trial,group=group,center=t['center'],rt_ms=t['rt'],camera_frames=n,repeats=repeats,
        start_frame0=times[0][1],end_frame0=times[-1][1],crop_x=x0,crop_y=y0,low=low,high=high,bytes=out.stat().st_size,
        md5=hashlib.md5(out.read_bytes()).hexdigest(),sha256=hashlib.sha256(out.read_bytes()).hexdigest())

# %% Write the pilot list first so the transfer can be checked during the remaining exports.
with ProcessPoolExecutor(workers) as pool, (dest/'manifest.csv').open('w',newline='') as stream:
    names=[]
    for i,rec in enumerate(pool.map(render,targets),1):
        if i==1:
            writer=csv.DictWriter(stream,fieldnames=rec)
            writer.writeheader()
        writer.writerow(rec)
        stream.flush()
        names.append(rec['name'])
        if i==3:
            (dest/'pilot.txt').write_text('\n'.join(names)+'\n')
        if i<=3 or i%20==0:print(i,rec['name'],flush=True)
assert len(names)==len(set(names))==200
assert set(names)=={path.name for path in (dest/'clips').iterdir()}
(dest/'remaining.txt').write_text('\n'.join(names[3:])+'\n')
