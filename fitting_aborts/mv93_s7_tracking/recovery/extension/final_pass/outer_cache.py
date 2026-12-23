# %% Recover full-resolution crops for the 6,074 trials whose earlier cache contains only training frames or is absent.
from video import cv2, np, pd, out, trials, clip_path
from concurrent.futures import ProcessPoolExecutor
import zlib, time
base=out/'recovery'/'extension'
dest=base/'final_pass'
cache=dest/'full'
cache.mkdir(exist_ok=True)
s=pd.read_csv(base/'split.csv').set_index('trial')
rows={r.trial:r for r in trials('all').itertuples()}
def save(t):
    path = cache/f'{t}.npy'
    if path.exists():
        return
    r = rows[t]
    i = int(s.at[t,'reference_frame0'])-r.start
    j = int(s.at[t,'exit_last_frame0'])-r.start
    ids = np.arange(i,j+1)
    cap = cv2.VideoCapture(str(clip_path(r)),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    crc = np.load(out/'dlc'/(clip_path(r).stem+'.npz'))['gray_crc32']
    a = np.empty((len(ids),256,448),dtype=np.uint8)
    k = 0
    for m in range(j+1):
        assert cap.grab()
        if m==ids[k]:
            ok,bgr = cap.retrieve()
            assert ok
            gray = bgr[:,:,0].copy()
            assert zlib.crc32(gray)==crc[m]
            a[k] = gray[244:,152:600]
            k += 1
    cap.release()
    assert k==len(a)
    with path.with_suffix('.tmp').open('wb') as f:
        np.save(f,a)
    path.with_suffix('.tmp').replace(path)
start = time.monotonic()
order=s.index[s.role.isin(['fit_A','fit_B','first_pass'])]
assert len(order)==6074
with ProcessPoolExecutor(9) as pool:
    for k,_ in enumerate(pool.map(save,order,chunksize=4),1):
        if k%500==0:
            print(k,round(time.monotonic()-start,1),flush=True)
print('complete',len(order))
