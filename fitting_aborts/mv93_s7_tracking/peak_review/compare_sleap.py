# %% Ganon's native SLEAP installation. Only coordinates, scores and camera digests leave the host.
from pathlib import Path
import numpy as np, subprocess, sys, json, hashlib, base64, zlib
from concurrent.futures import ThreadPoolExecutor
import tensorflow as tf

for gpu in tf.config.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
from sleap.nn.inference import SingleInstancePredictor

root = Path('/mnt/disk1/Rat_Videos/sleap')
model = root / 'models/241213_141055.single_instance.n=1123'
assert (
    hashlib.sha256((model / 'best_model.h5').read_bytes()).hexdigest()
    == '6f680fbb928ae5bf38ba275dbd07b88988319a1c13cd0d7ed9191be76e353a2f'
)
config = model / 'training_config.json'
names = json.loads(config.read_text())['model']['heads']['single_instance']['part_names']
print('MODEL ' + json.dumps(names), flush=True)
p = SingleInstancePredictor.from_trained_models(
    str(config), batch_size=8, peak_threshold=0.2, integral_refinement=True
)
if p.inference_model is None:
    p._initialize_inference_model()


@tf.function(input_signature=[tf.TensorSpec([None, 500, 700, 1], tf.uint8)])
def infer(images):
    pred = p.inference_model(images)
    return pred['instance_peaks'][:, 0], pred['instance_peak_vals'][:, 0]


# The launcher prepends the same stretch() implementation used on Lavos.
def decode(r):
    n = r['end'] - r['start']
    path = root / 'videos/setup3' / r['filename']
    buf = subprocess.check_output(
        [
            'ffmpeg',
            '-nostdin',
            '-v',
            'error',
            '-threads',
            '1',
            '-ss',
            f'{r["start"] / r["fps"]:.9f}',
            '-i',
            str(path),
            '-frames:v',
            str(n),
            '-pix_fmt',
            'gray',
            '-threads',
            '1',
            '-f',
            'rawvideo',
            '-',
        ]
    )
    raw = np.frombuffer(buf, np.uint8).reshape(n, 500, 700)
    img = np.stack([stretch(frame)[0] for frame in raw])
    return r['id'], hashlib.sha256(buf).hexdigest(), hashlib.sha256(img).hexdigest(), img


tasks = json.load(sys.stdin)
with ThreadPoolExecutor(2) as pool:
    for j in range(0, len(tasks), 5):
        for t, sha, digest, imgs in pool.map(decode, tasks[j : j + 5]):
            pts = []
            for start in range(0, len(imgs), 8):
                xy, scores = infer(imgs[start : start + 8, ..., None])
                pts.append(np.concatenate([xy.numpy(), scores.numpy()[..., None]], axis=-1))
            pred = np.concatenate(pts).astype('<f4')
            assert pred.shape == (len(imgs), len(names), 3)
            print('POSE', t, sha, digest, base64.b64encode(zlib.compress(pred)).decode(), flush=True)
