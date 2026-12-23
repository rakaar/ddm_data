# %% Runs on Ganon through stdin. Use physical camera time, not AVI playback time.
import gzip, itertools, json, sys
from pathlib import Path
import numpy as np

setup = Path('/mnt/disk1/Rat_Videos/sleap/videos/setup3')
requests = sorted(json.load(sys.stdin), key=lambda r: r['camera_csv'])
with gzip.GzipFile(fileobj=sys.stdout.buffer, mode='wb', compresslevel=3) as out:
    for name, group in itertools.groupby(requests, key=lambda r: r['camera_csv']):
        rows = list(group)
        counter, stamps = np.loadtxt(setup/name, delimiter=',', dtype=np.int64, usecols=[1, 2], unpack=True)
        ts = (stamps >> 25) + ((stamps >> 12) & 8191) / 8000
        dt = np.diff(ts)
        dt[dt < 0] += 128
        n = int(rows[0]['video_frames'])
        secs = np.r_[0, np.cumsum(dt)][:n]
        assert np.all(np.diff(secs) > 0) and abs(len(counter)-n) <= 2, name
        for r in rows:
            sound, scale = r['camera_sound_s'], r['clock_slope']
            left = int(secs.searchsorted(sound - .100 / scale))
            right = int(secs.searchsorted(sound + (r['rt_ms'] + 100) / 1000 / scale, side='right'))
            assert 0 < left < right < len(secs)
            times = (secs[left:right] - sound) * scale * 1000
            assert left + np.argmin(abs(times)) == r['scheduled_sound_nearest_frame'], r['trial']
            result = dict(trial=r['trial'], start=left, end=right, time_ms=times.round(6).tolist(),
                          counter=counter[left:right].tolist(), camera_extra_rows=len(counter)-n,
                          gap_left=int(counter[left]-counter[left-1]) != 1 or bool(dt[left-1] > .013),
                          gap_right=int(counter[right]-counter[right-1]) != 1 or bool(dt[right-1] > .013))
            out.write((json.dumps(result, separators=(',', ':'))+'\n').encode())
