# %% Local viewer. Playback uses the camera times, with the original 700 x 500 coordinate system.
import base64, json, sys
from pathlib import Path
from video import out, pd, trials, read_clip, stretch, cv2
here = Path(__file__).resolve().parent
split = sys.argv[1] if len(sys.argv)>1 else 'pilot'
assert split in ('pilot','all')
folder = out/split
assets = folder/'images'
assets.mkdir(exist_ok=True)
s = pd.read_csv(folder/'trials.csv')
cols = ['sound_ms','exit_ms','frame0','dlc_hp-c_x','dlc_hp-c_y','dlc_hp-c_score','x','y',
        'dx_from_reference','dy_from_reference','path_reason','pair_reason','step_error_px']
f = pd.read_csv(folder/'frames.csv.gz',usecols=['trial']+cols)
meta = trials(split).set_index('trial',drop=False)
assert set(meta.trial)==set(s.trial)==set(f.trial)
details = []
summaries = s.set_index('trial')
for t,g in f.groupby('trial',sort=False):
    row = summaries.loc[t].to_dict()
    row['trial'] = int(t)
    images = assets/f'{t}.js'
    if split=='pilot' and not images.exists():
        r = next(meta.loc[[t]].itertuples(index=False))
        a = read_clip(r)
        thumbs = [base64.b64encode(cv2.imencode('.jpg',stretch(img)[0],[cv2.IMWRITE_JPEG_QUALITY,87])[1]).decode() for img in a]
        images.with_suffix('.tmp').write_text(f'got({t},'+json.dumps(thumbs)+')')
        images.with_suffix('.tmp').replace(images)
    assert images.is_file() and images.stat().st_size>1000,images
    assert len(g)==meta.at[t,'n_frames']
    row['series'] = json.loads(g[cols].to_json(orient='values',double_precision=4))
    row['source'] = meta.at[t,'filename']
    del row['exit_dx'],row['exit_dy'],row['last_usable_ms']
    details.append(row)
template = (here/'review.html').read_text()
template = template.replace('/*ALL*/false',json.dumps(split=='all'))
(folder/'review.html').write_text(template.replace('/*RECORDS*/',json.dumps(details,separators=(',',':'),allow_nan=False)))
print('Viewer',len(details),'trials',sum(len(r['series']) for r in details),'frames')
