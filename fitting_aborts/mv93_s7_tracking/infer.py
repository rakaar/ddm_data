# %% Run the frozen MV model. Write unaltered DLC positions and likelihoods, before any motion checks.
import os, sys, time, hashlib, zlib
from video import out, trials, clip_path, read_clip, stretch, np, cv2
os.environ.update(DLClight='True',MPLBACKEND='Agg',NUMBA_CACHE_DIR=str(out/'numba'),
                  MPLCONFIGDIR=str(out/'mpl'),YOLO_CONFIG_DIR=str(out/'yolo'),
                  HF_HUB_OFFLINE='1',NO_ALBUMENTATIONS_UPDATE='1')
import torch, yaml, deeplabcut
from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner

split = sys.argv[1] if len(sys.argv)>1 else 'pilot'
weights = out/'weights'
cache = out/'dlc'
cache.mkdir(exist_ok=True)
torch.set_num_threads(2)
snap = weights/'snapshot-best-230.pt'
config = weights/'pytorch_config.yaml'
assert hashlib.sha256(snap.read_bytes()).hexdigest()=='2cd19b5d2ba88b0020b2b16ee0a1f8902ec327315cec1d16fb92dedc5527dbf8'
assert hashlib.sha256(config.read_bytes()).hexdigest()=='46c36c1132d8784f348049aad1f3fe5de4f6bc8184f1d2a7ad1081cc31c01768'
cfg = yaml.safe_load(config.read_text())
assert cfg['metadata']['bodyparts'][:4]==['hp-c','hp-l','hp-r','neck']
cfg['runner']['load_weights_only'] = True
print('DLC',deeplabcut.__version__,'PyTorch',torch.__version__, 'OpenCV',cv2.__version__,flush=True)
runner = get_pose_inference_runner(cfg,snap,batch_size=8,device='cuda')
frames = 0
elapsed = 0
# Optional disjoint workers on a shared GPU. Keep the original within-trial batch order.
work = trials(split)
if '--shard' in sys.argv:
    shard,total = map(int,sys.argv[sys.argv.index('--shard')+1].split('/'))
    assert 0<=shard<total
    work = work.iloc[shard::total]
    print('Shard',shard,'of',total,'trials',len(work),flush=True)
for i,r in enumerate(work.itertuples()):
    dest = cache/(clip_path(r).stem+'.npz')
    if dest.exists():
        continue
    deadline = time.monotonic()+120
    while '--wait' in sys.argv and not clip_path(r).exists() and time.monotonic()<deadline:
        time.sleep(.5)
    start = time.monotonic()
    raw = read_clip(r)
    imgs = [cv2.cvtColor(stretch(x)[0],cv2.COLOR_GRAY2RGB) for x in raw]
    pred = []
    for j in range(0,len(imgs),48):
        pred.extend(p['bodyparts'].reshape(-1,3)[:4] for p in runner.inference(imgs[j:j+48]))
    assert np.shape(pred)==(len(raw),4,3)
    with dest.with_suffix('.tmp').open('wb') as f:
        np.savez_compressed(f, points=np.asarray(pred), gray_crc32=[zlib.crc32(x) for x in raw])
    dest.with_suffix('.tmp').replace(dest)
    elapsed += time.monotonic()-start
    frames += len(raw)
    if i%10==0:
        print(i+1,r.trial,frames,'frames',round(elapsed,2),'s',flush=True)
print('complete',frames,round(elapsed,2),'seconds excluding fetch waits')
