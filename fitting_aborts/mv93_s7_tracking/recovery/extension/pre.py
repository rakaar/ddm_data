# %% Collect genuine earlier images to test the onset location, never future frames.
from video import cv2, np,pd,out,clip_path,trials
from concurrent.futures import ProcessPoolExecutor
import zlib,time
dest = out/'recovery'/'extension'
split = pd.read_csv(dest/'split.csv').set_index('trial')
rows = {r.trial:r for r in trials('all').itertuples()}
cache = dest/'pre'
cache.mkdir(exist_ok=True)
def extract(t):
    path = cache/f'{t}.npy'
    if path.exists():
        return
    r = rows[t]
    n = int(split.at[t,'reference_frame0'])-r.start
    cap = cv2.VideoCapture(str(clip_path(r)),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    crc = np.load(out/'dlc'/(clip_path(r).stem+'.npz'))['gray_crc32']
    a = np.empty((n,256,448),dtype=np.uint8)
    for k in range(n):
        ok,bgr = cap.read()
        assert ok
        gray = bgr[:,:,0].copy()
        assert zlib.crc32(gray)==crc[k]
        a[k] = gray[244:,152:600]
    cap.release()
    np.save(path,a)
targets = split.index[split.role.isin(['trial_control','session_control','target'])]
with ProcessPoolExecutor(7) as pool:
    list(pool.map(extract,targets,chunksize=8))
print('pre-sound clips',len(targets))
