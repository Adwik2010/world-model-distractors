"""Regenerate the locally locked crossover bank and full latent distance tables."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if (HERE.parent / 'confirm.py').is_file():
    sys.path.insert(0, str(HERE.parent))
import confirm
import torch
from vary import QUERIES, designs, sample, classes, audit

N = 128
SEED = 2026122919


def check():
    if not __debug__:
        raise RuntimeError('Run without -O')
    lock = json.loads((HERE / 'LOCK.json').read_text())
    for f, expected in lock.items():
        path = (confirm.ROOT / 'LOCK.json') if f == '../LOCK.json' else (HERE / f)
        assert hashlib.sha256(path.read_bytes()).hexdigest() == expected, f
    confirm.frozen_check()


def generate(weights, out):
    check()
    torch.set_num_threads(3)
    torch.set_num_interop_threads(1)
    out.mkdir(parents=True, exist_ok=False)
    nets = {m: confirm.WM(weights, m) for m in ('push', 'latent')}
    distances = {m: [] for m in nets}
    scenes, batch = [], []
    raw = {key: [] for key in ('initial', 'rgb', 'T', 'agent', 'states', 'contacts')}
    seen = set()
    for path in ('confirmed/scene_hashes.csv', 'replication/scenes.csv'):
        with (confirm.ROOT / path).open(newline='') as f:
            seen.update(row['digest'] for row in csv.DictReader(f))
    for i, params in enumerate(designs(N, SEED)):
        data, parts = sample(*params)
        digest = hashlib.sha256(b''.join(q.tobytes() for q in data)).hexdigest()
        assert digest not in seen
        seen.add(digest)
        x, h, a, y, labels, c, state = data
        raw['initial'].append(x[0].copy())
        raw['contacts'].append(c)
        raw['states'].append(state)
        for key, arr in dict(rgb=y, **parts).items():
            raw[key].append(arr[list(QUERIES)])
        digits = lambda arr: ''.join(map(str, arr))
        scenes.append(dict(scene=i, digest=digest, rgb_labels=digits(labels[0]),
                           agent_labels=digits(classes(parts['agent'])),
                           T_labels=digits(classes(parts['T'])), **audit(data, parts)))
        batch.append(data)
        if len(batch) < 8:
            continue
        x, h, a, y, labels = confirm.batch(batch)[:5]
        imgs = np.concatenate([x.reshape(-1, 224, 224, 3), y.reshape(-1, 224, 224, 3)])
        for m, net in nets.items():
            emb = confirm.encode(net, imgs, 8).numpy()
            pred, tgt = confirm.evaluate(net, emb, h, a, labels)
            for k in range(8):
                z = pred['ordered'][k, 0].astype(float)
                t = tgt[k, 0, labels[k, 0]].astype(float)
                d = ((z[:, None] - t[None])**2).mean(-1)
                assert np.isfinite(d).all()
                distances[m].append(d)
        batch = []
        print('processed', i+1, flush=True)
    assert not batch and len(scenes) == N
    confirm.write(out / 'scenes.csv', scenes)
    np.savez_compressed(out / 'ordered_d.npz', **{k: np.stack(v) for k, v in distances.items()})
    np.savez_compressed(out / 'render.npz', **{k: np.stack(v) for k, v in raw.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    generate(args.weights, args.out)
