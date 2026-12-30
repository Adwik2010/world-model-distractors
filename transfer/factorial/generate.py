"""Hybrid rival rendering. See PLAN.md before interpreting the contrasts."""
import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(1, str(HERE.parent))
from replay import queries


def render(params, state, block, disk, expected, layers):
    from arena.build import Arena
    init, hist, plans = params
    a = Arena()
    a.reset(*init)
    a.execute(hist.reshape(10, 2))
    assert np.array_equal(a.execute(plans[0, block]), state[block])
    assert np.array_equal(a.rgb(), expected[block])
    a.agent.position = tuple(state[disk, :2])
    a.space.reindex_shapes_for_body(a.agent)
    assert np.array_equal(a.state()[2:5], state[block, 2:5])
    rgb = a.rgb()
    circle, = a.agent.shapes
    penetration = circle.radius - min(
        p.point_query(a.agent.position).distance for p in a.polys)
    a.space.remove(circle)
    assert np.array_equal(a.rgb(), layers['T'][block])
    a.space.add(circle)
    a.space.remove(*a.polys)
    assert np.array_equal(a.rgb(), layers['agent'][disk])
    return rgb, penetration


def run(weights, out):
    import torch
    import confirm
    from transport import read
    from ablation.components import sample

    torch.set_num_threads(3)
    confirm.frozen_check()
    out.mkdir(exist_ok=False)
    rows = read(confirm.ROOT / 'third/scenes.csv')
    nets = {k: confirm.WM(weights, k) for k in ['push','latent']}
    panels = {k: [] for k in nets}
    rgb, depths, ids = [], [], []
    scenes, hybrid, batch_ids = [], [], []
    for s, params in enumerate(confirm.designs(n=128, seed=2026122917)):
        data, _, layers = sample(*params)
        digest = hashlib.sha256(b''.join(x.tobytes() for x in data)).hexdigest()
        assert digest == rows[s]['digest']
        x,h,a,y,l,c,state = data
        scenes.append(data)
        for q,m,z in queries(rows[s]):
            key = [s,q,m,z]
            query_imgs, dep = [y[q]], []
            for b,d in [(m,m),(m,z),(z,m),(z,z)]:
                image, depth = render(params, state, b, d, y, layers)
                if b==d:
                    assert np.array_equal(image,y[b])
                else:
                    hybrid.append(image)
                query_imgs.append(image)
                dep.append(depth)
            ids.append(key)
            batch_ids.append(key)
            depths.append(dep)
            rgb.append(query_imgs)
        if len(scenes) < 8:
            continue
        if batch_ids:
            x,h,a,y,l = confirm.batch(scenes)[:5]
            # Each identical target is encoded once. Remap back to the
            # complete bank before running the original prediction function.
            unique = [(k,j) for k in range(8) for j in range(10)
                      if j == l[k,0,j]]
            where = {pair:i for i,pair in enumerate(unique)}
            source = [where[k,l[k,0,j]] for k in range(8) for j in range(10)]
            imgs = np.concatenate((x.reshape(-1,224,224,3),
                                  np.stack([y[k,j] for k,j in unique]),
                                  np.stack(hybrid)))
            n = len(imgs)
            imgs = np.pad(imgs, ((0,(-n)%8),(0,0),(0,0),(0,0)), mode='edge')
            for name,net in nets.items():
                emb = confirm.encode(net,imgs,8).numpy()[:n]
                base = np.concatenate([emb[:24],emb[24:][source]])
                pred,tgt = confirm.evaluate(net,base,h,a,l)
                others = emb[24+len(unique):]
                for u, (scene,q,m,z) in enumerate(batch_ids):
                    k = scene % 8
                    f = pred['ordered'][k,0,q].astype(float)
                    bank = tgt[k,0]
                    targets = np.stack([bank[q],bank[m],others[2*u],
                                        others[2*u+1],bank[z]]).astype(float)
                    panels[name].append(((f-targets)**2).mean(axis=1))
        scenes, hybrid, batch_ids = [], [], []
        print('processed', s+1, 'queries', len(ids), flush=True)
    assert len(ids) and not scenes
    np.savez_compressed(out/'distances.npz', ids=ids, depth=depths, **panels)
    np.savez_compressed(out/'images.npz', rgb=np.array(rgb))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    if not __debug__:
        raise RuntimeError('Do not use -O')
    run(args.weights, args.out)
