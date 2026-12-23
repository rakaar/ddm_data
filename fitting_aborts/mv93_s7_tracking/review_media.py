# %% Compact review copies from the full-resolution cache. Tracking never reads these lossy previews.
import base64, json, struct, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from video import np, out, read_clip, stretch, clip_path, trials
from packet_cache import ffmpeg

dest = out/'all'/'images'
dest.mkdir(exist_ok=True,parents=True)
d = trials('all')
if '--limit' in sys.argv:
    d = d.iloc[:int(sys.argv[sys.argv.index('--limit')+1])]
workers = 5
cmd = [ffmpeg,'-nostdin','-v','error','-f','rawvideo','-pix_fmt','gray','-s','700x500',
       '-r','30','-i','-','-filter_threads','1','-threads','1','-pix_fmt','yuv420p',
       '-c:v','libvpx','-deadline','realtime','-cpu-used','8','-g','120','-lag-in-frames','0',
       '-auto-alt-ref','0','-crf','12','-b:v','10M','-f','ivf','-']

def preview(r):
    path = dest/f'{r.trial}.js'
    if path.exists():
        return
    deadline = time.monotonic()+600
    while '--wait' in sys.argv and not clip_path(r).exists() and time.monotonic()<deadline:
        time.sleep(2)
    raw = read_clip(r)
    pixels = np.array([stretch(g)[0] for g in raw])
    buf = subprocess.check_output(cmd,input=pixels.tobytes())
    assert buf[:4]==b'DKIF' and buf[8:12]==b'VP80'
    # IVF has a 32-byte header and a size and timestamp on each compressed frame.
    # Require exactly one display frame at each index, with no reordered frames.
    chunks = []
    offset = 32
    while offset<len(buf):
        length,index = struct.unpack_from('<IQ',buf,offset)
        assert index==len(chunks)
        offset += 12
        chunk = buf[offset:offset+length]
        assert len(chunk)==length and chunk[0] & 16
        chunks.append(base64.b64encode(chunk).decode('ascii'))
        offset += length
    assert len(chunks)==r.n_frames
    path.with_suffix('.tmp').write_text(f'gotVideo({r.trial},'+json.dumps(chunks,separators=(',',':'))+')')
    path.with_suffix('.tmp').replace(path)

start = time.monotonic()
rows = d.itertuples()
with ThreadPoolExecutor(workers) as pool:
    for first in range(0,len(d),100):
        list(pool.map(preview,islice(rows,100)))
        print(min(first+100,len(d)),round(time.monotonic()-start,1),'s',flush=True)
