# %% Compare the two frozen networks on the hosted MV93 review sample.
# Use the four stages in order. The two inference stages can run concurrently.
import base64, gzip, hashlib, inspect, json, os, shlex, subprocess, sys, time, zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import pandas as pd

stage = sys.argv[1]
assert stage in ('prepare', 'dlc', 'sleap', 'pack')
run = Path(os.environ['MV93_RUN'])
site = Path(os.environ.get('MV93_SITE_EXPORT', run / 'peak_review/hosted'))
root = Path(os.environ.get('MV93_COMPARE_ROOT', run / 'peak_review/comparison'))
review = run / 'peak_review/public'
root.mkdir(parents=True, exist_ok=True)

# %% Verify the three contiguous segments against the camera cache and both hosted manifests.
if stage == 'prepare':
    catalog = {
        t['id']: t for t in json.loads((review / 'catalog.json').read_text())['trials'] if not t['extra']
    }
    clips = json.loads((site / 'lib/clips.json').read_text())
    cam = {t['trial']: t for t in json.loads((site / 'choice-v1/input.json').read_text())}
    hashes = [json.loads((site / 'worker' / f'{k}Hashes.json').read_text()) for k in ('frame', 'choice')]
    assert set(catalog) == set(cam) == {c['id'] for c in clips} and len(clips) == 200
    for k in ('gray', 'dlc', 'sleap', 'pre', 'packs'):
        (root / k).mkdir(exist_ok=True)
    tasks = []
    for c in clips:
        t = c['id']
        r = cam[t]
        s = catalog[t]
        assert c['ref'] == s['frames'][s['start']][1] == r['start']
        j = max(k for k, f in enumerate(s['frames']) if f[0] <= -50)
        pre = s['frames'][j : s['start']]
        assert pre[0][0] > -59 and pre[0][1] + len(pre) == c['ref']
        end = c['ref'] + len(c['ms'])
        assert end == json.loads((site / f'choice-v1/{t}.json').read_text())['end']
        assert c['ms'][-2] < c['choiceMs'] <= c['ms'][-1]
        tasks.append(
            dict(
                id=t,
                filename=r['filename'],
                start=pre[0][1],
                fps=r['fps'],
                end=end,
                preMs=[round(f[0], 3) for f in pre],
                band=c['band'],
                exitFrame=c['exitFrame'] + len(pre),
                ms=[round(f[0], 3) for f in pre]
                + [round(f[0], 3) for f in s['frames'][s['start'] : s['end'] + 1]]
                + c['ms'][c['exitFrame'] + 1 :],
            )
        )
    (root / 'tasks.json').write_text(json.dumps(tasks))
    print(
        len(tasks),
        sum(t['end'] - t['start'] for t in tasks),
        'frames',
        min(t['ms'][0] for t in tasks),
        max(t['ms'][0] for t in tasks),
        flush=True,
    )

    def unpack(r):
        t = r['id']
        s = catalog[t]
        n = len(r['preMs'])
        i = s['start']

        def decode(blob):
            return (
                np.frombuffer(gzip.decompress(blob), np.uint8)
                .reshape(-1, 500, 700)
                .cumsum(axis=0, dtype=np.uint8)
            )

        base = decode((review / f'clips/{t}.gray').read_bytes())
        assert hashlib.sha256(base).hexdigest() == s['digest']
        pieces = [base[i - n : i]]
        for segment, h in zip(('frames-v1', 'choice-v1'), hashes):
            b = (site / segment / f'{t}.bin').read_bytes()
            assert hashlib.sha256(b).hexdigest() == h[str(t)]
            pieces.append(decode(b))
        raw = np.concatenate(pieces)
        assert len(raw) == len(r['ms']) == r['end'] - r['start']
        overlap = base[i - n :][: len(raw)]
        assert np.array_equal(overlap, raw[: len(overlap)]), t
        assert np.all(np.diff(r['ms']) > 0)
        np.save(root / f'gray/{t}.npy', raw)
        pre = raw[:n].copy()
        pre[1:] = pre[1:] - pre[:-1]
        (root / f'pre/{t}.bin').write_bytes(gzip.compress(memoryview(pre), compresslevel=2, mtime=0))
        return t, hashlib.sha256(raw).hexdigest()

    with ProcessPoolExecutor(5) as pool:
        sha = dict(pool.map(unpack, tasks))
    (root / 'sha.json').write_text(json.dumps(sha))
    print('All camera packs verified', len(sha), flush=True)

# %% On Lavos use the MV rat checkpoint and preserve all coordinates, including low scores.
if stage == 'dlc':
    from video import out, stretch, cv2

    os.environ.update(
        DLClight='True',
        MPLBACKEND='Agg',
        NUMBA_CACHE_DIR=str(out / 'numba'),
        MPLCONFIGDIR=str(out / 'mpl'),
        YOLO_CONFIG_DIR=str(out / 'yolo'),
        HF_HUB_OFFLINE='1',
        NO_ALBUMENTATIONS_UPDATE='1',
    )
    sys.modules['coverage'] = (
        None  # Disable optional Numba code-coverage integration for this inference process.
    )
    import torch, yaml, deeplabcut
    from deeplabcut.pose_estimation_pytorch.apis.utils import get_pose_inference_runner

    weights = out / 'weights'
    torch.set_num_threads(2)
    snap = weights / 'snapshot-best-230.pt'
    config = weights / 'pytorch_config.yaml'
    assert (
        hashlib.sha256(snap.read_bytes()).hexdigest()
        == '2cd19b5d2ba88b0020b2b16ee0a1f8902ec327315cec1d16fb92dedc5527dbf8'
    )
    assert (
        hashlib.sha256(config.read_bytes()).hexdigest()
        == '46c36c1132d8784f348049aad1f3fe5de4f6bc8184f1d2a7ad1081cc31c01768'
    )
    cfg = yaml.safe_load(config.read_text())
    assert cfg['metadata']['bodyparts'][:4] == ['hp-c', 'hp-l', 'hp-r', 'neck']
    cfg['runner']['load_weights_only'] = True
    print('DLC', deeplabcut.__version__, 'PyTorch', torch.__version__, 'OpenCV', cv2.__version__, flush=True)
    runner = get_pose_inference_runner(cfg, snap, batch_size=8, device='cuda')
    tasks = json.loads((root / 'tasks.json').read_text())
    (root / 'dlc_names.json').write_text(json.dumps(cfg['metadata']['bodyparts']))
    t0 = time.time()
    for i, r in enumerate(tasks):
        t = r['id']
        dest = root / f'dlc/{t}.npz'
        if dest.exists():
            continue
        raw = np.load(root / f'gray/{t}.npy')
        imgs = np.stack([stretch(frame)[0] for frame in raw])
        pred = []
        for j in range(0, len(imgs), 48):
            batch = [cv2.cvtColor(x, cv2.COLOR_GRAY2RGB) for x in imgs[j : j + 48]]
            pred.extend(p['bodyparts'].reshape(-1, 3) for p in runner.inference(batch))
        pred = np.asarray(pred)
        assert pred.shape == (len(raw), 30, 3)
        tmp = dest.with_suffix('.partial.npz')
        np.savez_compressed(tmp, points=pred, normalized_sha=hashlib.sha256(imgs).hexdigest())
        tmp.replace(dest)
        if not i % 10:
            print(i + 1, t, len(raw), round(time.time() - t0, 2), flush=True)
    print('complete', len(tasks))

# %% On Ganon decode the same camera intervals. Send only code and trial metadata over SSH.
if stage == 'sleap':
    from video import stretch

    tasks = json.loads((root / 'tasks.json').read_text())
    tasks = sorted(
        (r for r in tasks if not (root / f'sleap/{r["id"]}.npz').exists()),
        key=lambda r: (r['filename'], r['start']),
    )
    if not tasks:
        print('All SLEAP trials cached')
        sys.exit(0)
    raw_hash = json.loads((root / 'sha.json').read_text())
    code = inspect.getsource(stretch) + '\n' + Path(__file__).with_name('compare_sleap.py').read_text()
    ssh = ['ssh', '-o', 'BatchMode=yes', '-o', 'StrictHostKeyChecking=yes']
    if os.getenv('MV93_SOCKET'):
        ssh += ['-S', os.environ['MV93_SOCKET']]
    ssh.append('rlab@ganon')
    cmd = (
        'cd /tmp && OPENBLAS_NUM_THREADS=1 TF_CPP_MIN_LOG_LEVEL=2 OMP_NUM_THREADS=4 TF_NUM_INTRAOP_THREADS=4 TF_NUM_INTEROP_THREADS=2 PYTHONDONTWRITEBYTECODE=1 /home/rlab/anaconda3/envs/sleap/bin/python -c '
        + shlex.quote(code)
    )
    t0 = time.time()
    with subprocess.Popen(ssh + [cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as p:
        p.stdin.write(json.dumps(tasks))
        p.stdin.close()
        done = 0
        for line in p.stdout:
            if line.startswith('MODEL '):
                (root / 'sleap_names.json').write_text(line[6:])
                continue
            if not line.startswith('POSE '):
                print(line[:200], flush=True)
                continue
            _, t, sha, digest, b = line.split()
            assert sha == raw_hash[t]
            pred = np.frombuffer(zlib.decompress(base64.b64decode(b)), dtype='<f4').reshape(-1, 30, 3)
            assert len(pred) == len(tasks[done]['ms']) and int(t) == tasks[done]['id']
            np.savez_compressed(root / f'sleap/{t}.npz', points=pred, normalized_sha=digest)
            done += 1
            if done % 10 == 0 or done == 1:
                print(done, t, len(pred), round(time.time() - t0, 2), flush=True)
        assert p.wait() == 0 and done == len(tasks)

# %% Keep missing coordinates as NaNs. Each gzip file contains pre-sound pixels followed by
# float32 [frame, model, landmark, x/y/score]. Check that the input hashes match for every trial.
if stage == 'pack':
    tasks = json.loads((root / 'tasks.json').read_text())
    names = json.loads((root / 'dlc_names.json').read_text())
    assert names == json.loads((root / 'sleap_names.json').read_text()) and len(names) == 30
    manifest = pd.read_csv(run / 'manifest.csv').set_index('trial')
    rows = []
    trials = []
    hashes = {}
    pre_ms = {}
    old_diff = []
    for r in tasks:
        t = r['id']
        ms = np.array(r['ms'])
        n = len(ms)
        pre = len(r['preMs'])
        exit_i = r['exitFrame']
        with np.load(root / f'dlc/{t}.npz') as a, np.load(root / f'sleap/{t}.npz') as b:
            assert a['normalized_sha'] == b['normalized_sha'], t
            points = np.stack([a['points'], b['points']], axis=1).astype('<f4')
        assert points.shape == (n, 2, 30, 3) and np.array_equal(
            np.isnan(points[..., 0]), np.isnan(points[..., 1])
        )
        assert ms[pre] <= 0 < ms[pre + 1] and np.all(np.diff(ms) > 0)
        # Verify per-frame consistency with the old DLC estimates on the overlap.
        row = manifest.loc[t]
        with np.load(run / f'dlc/{t}_{row.start}_{row.end}.npz') as old:
            j = r['start'] - row.start
            expected = old['points'][j : j + exit_i + 1, :4]
            assert len(expected) == exit_i + 1 and j >= 0
            old_diff.append(np.linalg.norm(expected[:, :, :2] - points[: exit_i + 1, 0, :4, :2], axis=2))
        body = gzip.decompress((root / f'pre/{t}.bin').read_bytes()) + points.tobytes()
        assert len(body) == pre * 350000 + n * 2 * 30 * 3 * 4
        pack = gzip.compress(body, compresslevel=2, mtime=0)
        assert gzip.decompress(pack) == body
        (root / f'packs/{t}.bin').write_bytes(pack)
        hashes[t] = hashlib.sha256(pack).hexdigest()
        pre_ms[t] = r['preMs']
        d = np.linalg.norm(points[:, 0, :, :2] - points[:, 1, :, :2], axis=2)
        a = points[:, 0, 0]
        b = points[:, 1, 0]
        valid = np.isfinite(d[:, 0])
        rows.append(
            pd.DataFrame(
                dict(
                    trial=t,
                    band=r['band'],
                    frame0=np.arange(r['start'], r['end']),
                    ms=ms,
                    phase=np.where(
                        np.arange(n) < pre,
                        'before',
                        np.where(np.arange(n) <= exit_i, 'sound_to_exit', 'after_exit'),
                    ),
                    sound=np.arange(n) == pre,
                    exit=np.arange(n) == exit_i,
                    choice=np.arange(n) == n - 1,
                    dlc_x=a[:, 0],
                    dlc_y=a[:, 1],
                    dlc_score=a[:, 2],
                    sleap_x=b[:, 0],
                    sleap_y=b[:, 1],
                    sleap_score=b[:, 2],
                    distance_px=d[:, 0],
                )
            )
        )
        trials.append(
            dict(
                trial=t,
                session=row.session,
                band=r['band'],
                filename=r['filename'],
                start=r['start'],
                last=r['end'] - 1,
                n=n,
                first_ms=ms[0],
                last_ms=ms[-1],
                dlc_present=int(np.isfinite(a[:, 0]).sum()),
                sleap_present=int(np.isfinite(b[:, 0]).sum()),
                both=int(valid.sum()),
                median_distance_px=np.nanmedian(d[:, 0]),
                max_distance_px=np.nanmax(d[:, 0]),
                over20=int((d[:, 0] > 20).sum()),
                gaps=int((np.diff(ms) > 13).sum()),
            )
        )
    for name, obj in [('compareHashes', hashes), ('comparePre', pre_ms), ('parts', names)]:
        (root / (name + '.json')).write_text(json.dumps(obj, indent=2) + '\n')
    frame = pd.concat(rows)
    summary = pd.DataFrame(trials)
    frame.to_csv(root / 'frames.csv', index=False)
    summary.to_csv(root / 'trials.csv', index=False)
    print('DLC replay error median/p99/max', np.percentile(np.concatenate(old_diff), [50, 99, 100]))
    print(
        'both complete',
        sum(summary.both == summary.n),
        'per model',
        sum(summary.dlc_present == summary.n),
        sum(summary.sleap_present == summary.n),
    )
    for key, f in [
        ('all', frame),
        *frame.groupby('phase'),
        *frame.groupby('band'),
        *((e, frame[frame[e]]) for e in ['sound', 'exit', 'choice']),
    ]:
        s = f.distance_px
        print(
            key,
            'frames',
            len(f),
            'DLC',
            f.dlc_x.count(),
            'SLEAP',
            f.sleap_x.count(),
            'both',
            s.count(),
            'median',
            s.median(),
            'p90',
            s.quantile(0.9),
            'within 10',
            sum(s <= 10),
            'over 20',
            sum(s > 20),
            'trials over 20',
            f[s > 20].trial.nunique(),
        )
    print('gaps', summary.loc[summary.gaps > 0, ['trial', 'gaps']])
    print('Trials with missing SLEAP center', sum(summary.sleap_present < summary.n))
    print(summary.sort_values('over20', ascending=False).head(3).to_string(index=False))
