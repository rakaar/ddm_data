# %% Ganon. Seek by AVI frame number only after timestamp lookup. Grayscale is lossless after decoding.
from pathlib import Path
import json, sys, subprocess, hashlib
from concurrent.futures import ThreadPoolExecutor

setup = Path('/mnt/disk1/Rat_Videos/sleap/videos/setup3')
requests = json.load(sys.stdin)

def clip(r):
    n = r['end']-r['start']
    cmd = ['ffmpeg','-nostdin','-loglevel','error','-threads','1','-ss',f"{r['start']/r['avi_playback_fps']:.9f}",
           '-i',str(setup/r['filename']),'-frames:v',str(n),'-pix_fmt','gray','-threads','1',
           '-c:v','ffv1','-f','matroska','-']
    if r.get('packets'):
        # Compute the reference from the very same seek and grayscale conversion as standard fetch.
        raw = subprocess.check_output(cmd[:cmd.index('-c:v')]+['-f','rawvideo','-'])
        assert len(raw)==n*350000
        buf = subprocess.check_output(cmd[:cmd.index('-frames:v')]+[
            '-map','0:v:0','-c:v','copy','-frames:v',str(n+25),'-f','m4v','-'])
        header = [r['trial'],len(buf),n,hashlib.sha256(raw[:350000]).hexdigest(),hashlib.sha256(raw).hexdigest()]
        return (json.dumps(header)+'\n').encode()+buf
    buf = subprocess.check_output(cmd)
    return (json.dumps([r['trial'],len(buf)])+'\n').encode()+buf

# Limit prefetched clips so both CPU and memory stay bounded on a shared machine.
with ThreadPoolExecutor(2) as pool:
    for i in range(0,len(requests),6):
        for payload in pool.map(clip,requests[i:i+6]):
            sys.stdout.buffer.write(payload)
            sys.stdout.buffer.flush()
