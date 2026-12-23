# %% Measure motion in native pixels. Keep unscreened predictions and every rejection reason.
from video import out, trials, clip_path, read_clip, np, pd
from motion import track
import gzip, json, sys, zlib, time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice

split = sys.argv[1] if len(sys.argv)>1 else 'pilot'
d = trials(split)
with gzip.open(out/'camera.jsonl.gz','rt') as f:
    camera = {m['trial']:m for m in map(json.loads,f)}
results = out/split
results.mkdir(exist_ok=True)
parts = ['hp-c','hp-l','hp-r','neck']
summary = []
start = time.monotonic()

# Workers only share the immutable clock table. Commit results in manifest order.
def measure(item):
    count,r = item
    h = camera[r.trial]
    predictions = out/'dlc'/(clip_path(r).stem+'.npz')
    deadline = time.monotonic()+600
    while '--wait' in sys.argv and not predictions.exists() and time.monotonic()<deadline:
        time.sleep(1)
    raw = read_clip(r)
    with np.load(predictions) as file:
        assert np.array_equal(file['gray_crc32'],[zlib.crc32(x) for x in raw])
        points = file['points']
    ms = np.array(h['time_ms'])
    counter = np.array(h['counter'],dtype=np.int64)
    assert len(ms)==len(raw)==len(points) and (r.start,r.end)==(h['start'],h['end'])
    values = track(raw,points[:,0],ms,counter)
    k = np.flatnonzero(values['reference']).item()
    j = np.flatnonzero(ms<=r.rt_ms)[-1]
    ok = values['path_reason']=='ok'
    through = bool(ok[j] and r.rt_ms-ms[j]<=13 and not (j+1<len(ms) and values['gap_before'][j+1]))
    data = dict(trial=r.trial,session=r.session,split=r.split,rt_ms=r.rt_ms,frame0=np.arange(r.start,r.end),
                sound_ms=ms,exit_ms=ms-r.rt_ms,counter=counter)
    for i,part in enumerate(parts):
        for col,suffix in enumerate(['x','y','score']):
            data[f'dlc_{part}_{suffix}'] = points[:,i,col]
    data.update(values)
    lines = pd.DataFrame(data).to_csv(header=count==0,index=False,float_format='%.6f')
    # Count every pair after the reference up through the last pre-exit frame.
    sl = slice(k+1,j+1)
    flags = values['path_reason'][k:j+1]
    stop = 'ok' if through else (flags[flags!='ok'][0] if not ok[j] else 'exit_gap')
    row = dict(trial=r.trial,session=r.session,split=r.split,rt_ms=r.rt_ms,choice=r.choice,
        success=r.success,frames=len(ms),reference_ms=ms[k],exit_last_ms=ms[j],anchor_ok=ok[k],
        through_exit=through,whole_clip=bool(ok.all() and not r.edge_gap),reason=stop,
        to_exit_pairs=j-k,matched_5px=int(np.sum(values['step_error_px'][sl]<=5)),
        jumps_to_exit=int(np.sum(values['dlc_step_px'][sl]>40)),
        usable_to_exit=int(ok[k:j+1].sum()),usable_total=int(ok.sum()),
        last_usable_ms=ms[ok][-1] if ok.any() else np.nan,
        exit_dx=values['dx_from_reference'][j] if through else np.nan,
        exit_dy=values['dy_from_reference'][j] if through else np.nan,
        camera_extra_rows=h['camera_extra_rows'],counter_gaps=r.gaps)
    return row,lines

workers = int(sys.argv[sys.argv.index('--workers')+1]) if '--workers' in sys.argv else 1
rows = enumerate(d.itertuples())
with ThreadPoolExecutor(workers) as pool, gzip.open(results/'frames.tmp.gz','wt',compresslevel=3) as dest:
    for first in range(0,len(d),100):
        batch = list(islice(rows,100))
        for row,lines in pool.map(measure,batch):
            summary.append(row)
            dest.write(lines)
        if split=='all':
            pd.DataFrame(summary).to_csv(results/'progress.tmp',index=False,float_format='%.6f')
            (results/'progress.tmp').replace(results/'progress.csv')
        print(len(summary),round(time.monotonic()-start,1),'s',flush=True)
(results/'frames.tmp.gz').replace(results/'frames.csv.gz')
s = pd.DataFrame(summary)
s.to_csv(results/'trials.csv',index=False,float_format='%.6f')
if split=='all':
    (results/'progress.csv').unlink(missing_ok=True)
s['rt_band'] = pd.cut(s.rt_ms,[0,200,350,600],include_lowest=True,labels=['0–200','>200–350','>350–600'])
for group in [['split'],['split','rt_band'],['split','choice'],['split','reason']]:
    table = s.groupby(group,observed=True).agg(n=('trial','size'),anchors=('anchor_ok','sum'),
        through_exit=('through_exit','sum'),whole=('whole_clip','sum'),pairs=('to_exit_pairs','sum'),
        agree=('matched_5px','sum'),large_steps=('jumps_to_exit','sum'))
    print(table.to_string())
    table.to_csv(results/('_'.join(group)+'.csv'))
