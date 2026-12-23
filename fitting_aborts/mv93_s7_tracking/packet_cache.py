# %% Optional low-bandwidth transfer. Decode the original MPEG-4 packets only on exact pixel agreement.
import hashlib, os, subprocess
from video import cv2, np

ffmpeg = os.getenv('MV93_FFMPEG','/home/rlab/miniforge3/envs/DEEPLABCUT/lib/python3.12/site-packages/imageio_ffmpeg/binaries/ffmpeg-linux-x86_64-v7.0.2')

def cache_packets(job):
    path, packets, n, first_hash, clip_hash = job
    cmd = [ffmpeg,'-nostdin','-v','error','-threads','1','-f','m4v','-i','-',
           '-pix_fmt','gray','-threads','1','-fps_mode','passthrough','-f','rawvideo','-']
    buf = memoryview(subprocess.check_output(cmd,input=packets))
    # Packet copy starts at a preceding key frame. Require a match on the ENTIRE requested grayscale clip.
    stride = 700*500
    for start in range(0,len(buf)-n*stride+1,stride):
        if hashlib.sha256(buf[start:start+stride]).hexdigest()!=first_hash:
            continue
        pixels = buf[start:start+n*stride]
        if hashlib.sha256(pixels).hexdigest()==clip_hash:
            break
    else:
        raise ValueError(f'No byte-exact packet decode for {path.name}. Use standard fetch for this clip.')
    tmp = path.with_suffix('.partial.mkv')
    writer = cv2.VideoWriter(str(tmp),cv2.CAP_FFMPEG,cv2.VideoWriter_fourcc(*'FFV1'),100,(700,500),False)
    assert writer.isOpened()
    for frame in np.frombuffer(pixels,dtype=np.uint8).reshape(n,500,700):
        writer.write(frame)
    writer.release()
    # Read through the same decoder as DLC before publishing the local cache entry.
    cap = cv2.VideoCapture(str(tmp),cv2.CAP_FFMPEG,[cv2.CAP_PROP_N_THREADS,1])
    check = hashlib.sha256()
    while True:
        ok,img = cap.read()
        if not ok:
            break
        check.update(img[:,:,0].copy())
    cap.release()
    if check.hexdigest()!=clip_hash:
        raise ValueError(f'Local clip verification failed for {path.name}')
    tmp.replace(path)
    return path.name,clip_hash
