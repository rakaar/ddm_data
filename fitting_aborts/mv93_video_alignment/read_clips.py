# %% Run via SSH on Ganon. Read only the fixed windows requested on stdin.
import sys, csv, json, base64, itertools, subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np

# %% Parameters
root = Path('/mnt/disk1/Rat_Videos/sleap/videos/setup3')
pre, post = 0.18, 3.2
requests = sorted(csv.DictReader(sys.stdin),key=lambda q:(q['filename'],float(q['camera_sound_s'])))

# %% Convert actual camera timestamps to AVI frame indices. Seek in AVI time only at the end.
def get_clip(q):
    sound = float(q['camera_sound_s'])
    start, stop = np.searchsorted(seconds, [sound-pre,sound+post])
    start = max(start,0)
    stop = min(stop,n_frames)
    cmd = ['ffmpeg','-nostdin','-v','error','-threads','1','-ss',f'{start/fps:.9f}',
           '-i',str(root/q['filename']),'-frames:v',str(stop-start),'-vf','scale=175:125:flags=area,format=gray',
           '-c:v','libx264','-preset','ultrafast','-crf','12','-threads','1','-f','h264','-']
    buf = subprocess.check_output(cmd)
    times = (seconds[start:stop]-sound)*float(q['slope'])
    return json.dumps(dict(trial=int(q['trial']),start=int(start),stop=int(stop),n_frames=n_frames,
                           n_camera=len(seconds),fps=fps,streams=streams,times=times.round(7).tolist(),
                           video=base64.b64encode(buf).decode()))

with ThreadPoolExecutor(max_workers=2) as pool:
    for name, items in itertools.groupby(requests, key=lambda q:q['filename']):
        group = list(items)
        info = json.loads(subprocess.check_output(['ffprobe','-v','error','-show_entries',
                      'stream=codec_type,avg_frame_rate,nb_frames','-of','json',str(root/name)]))['streams']
        streams = [s['codec_type'] for s in info]
        video = next(s for s in info if s['codec_type']=='video')
        num,den = map(int,video['avg_frame_rate'].split('/'))
        fps = num/den
        n_frames = int(video['nb_frames'])
        a = np.loadtxt(root/group[0]['camera_csv'],delimiter=',',dtype=np.int64,usecols=[2])
        t = (a>>25) + ((a>>12)&8191)/8000
        dt = np.diff(t)
        dt[dt<0] += 128
        seconds = np.r_[0,np.cumsum(dt)]
        assert abs(len(seconds)-n_frames)<=2
        for line in pool.map(get_clip,group):
            print(line,flush=True)
