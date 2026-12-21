# %% On Ganon, translate the endpoints to the first and last frames inside each window.
import csv, sys, itertools
from pathlib import Path
import numpy as np
root = Path('/mnt/disk1/Rat_Videos/sleap/videos/setup3')
requests = sorted(csv.DictReader(sys.stdin), key=lambda r:r['camera_csv'])
out=csv.writer(sys.stdout)
out.writerow(['trial','first_frame','last_frame','cnp_nearest_frame','scheduled_sound_nearest_frame'])
for name, rows in itertools.groupby(requests,key=lambda r:r['camera_csv']):
    rows = list(rows)
    a = np.loadtxt(root/name,delimiter=',',dtype=np.int64,usecols=[2])
    t = (a>>25) + ((a>>12)&8191)/8000
    dt = np.diff(t)
    dt[dt<0] += 128
    seconds = np.r_[0,np.cumsum(dt)][:int(rows[0]['avi_frames_or_packets'])]
    assert np.all(np.diff(seconds)>0)
    for row in rows:
        first = seconds.searchsorted(float(row['camera_start_elapsed_s']))
        last = seconds.searchsorted(float(row['camera_end_elapsed_s']),side='right')-1
        assert first<=last and last<len(seconds)
        indices=[]
        for col in ['camera_cnp_s','camera_sound_s']:
            if not row[col]:
                indices.append('')
                continue
            t=float(row[col])
            j=seconds.searchsorted(t)
            assert 0<j<len(seconds)
            indices.append(j-1 if t-seconds[j-1]<=seconds[j]-t else j)
        out.writerow([row['trial'],first,last,*indices])
