"""Post-lock PushT diagnostics. See README.md for the two distinct scoring questions."""
import argparse
import csv
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

import confirm
import push
from arena.build import Arena, PROGRAM, designs
from frozen import WM, encode

MODELS = ('push', 'latent')
MODES = ('ordered', 'pooled', 'reverse', 'last', 'unscaled', 'persist')
PARTS = ('T', 'agent')
K = len(PROGRAM)
PAIRS = np.triu_indices(K, 1)


def digits(a):
    return ''.join(str(int(i)) for i in a)


def classes(images):
    first = {}
    return np.array([first.setdefault(im.tobytes(), j) for j, im in enumerate(images)])


def sample(init, history, plans):
    """Replay confirm.sample, with two extra renders after each branch is complete."""
    ref = Arena()
    ref.reset(*init)
    x = [ref.rgb()]
    for cmd in history:
        ref.execute(cmd)
        x.append(ref.rgb())
    assert ref.contacts == 0
    y, contacts, states, blocks, agents = [], [], [], [], []
    for cmd in plans[0]:
        a = Arena()
        a.reset(*init)
        a.execute(history.reshape(10, 2))
        assert np.array_equal(a.state(), ref.state()) and a.contacts == 0
        states.append(a.execute(cmd))
        y.append(a.rgb())
        contacts.append(a.contacts)
        # No more physics steps. The polygons still define the fixed goal overlay.
        circle, = a.agent.shapes
        a.space.remove(circle)
        blocks.append(a.rgb())
        a.space.add(circle)
        a.space.remove(*a.polys)
        agents.append(a.rgb())
        assert np.array_equal(a.state(), states[-1])
    original = (np.stack(x), history, plans[:1], np.stack(y), classes(y)[None],
                np.array(contacts), np.stack(states))
    return original, ref.state(), dict(T=np.stack(blocks), agent=np.stack(agents))


def center(image):
    # Blue disk only. The grey T, green target, walls and background fail this cut.
    y, x = np.nonzero(image[..., 2].astype(int) - image[..., 0] > 100)
    assert len(x)
    return np.array([x.mean(), y.mean()])


def displacement(history, actions):
    """Pusher-only PD integrator from rest. Translation cancels, T state unused."""
    pos = np.zeros((K, 2))
    vel = np.zeros_like(pos)
    past = np.broadcast_to(history.reshape(1, 10, 2), (K, 10, 2))
    for step in np.concatenate((past, actions), axis=1).transpose(1, 0, 2):
        goal = pos + 100 * step
        for _ in range(10):
            vel += .01 * (100 * (goal - pos) - 20 * vel)
            pos += .01 * vel
    return pos


def conflicts(rgb, part):
    return sum(len(set(part[rgb == c])) > 1 for c in set(rgb))


def bounds(rgb, answers, part):
    """Itemwise possible hits if an RGB class has multiple part outcomes."""
    same_rgb = answers[:, None] == rgb[None, :]
    same_part = part[:, None] == part[None, :]
    assert same_rgb.any(1).all()
    lower = (~same_rgb | same_part).all(1)
    upper = (same_rgb & same_part).any(1)
    if not conflicts(rgb, part):
        assert np.array_equal(lower, upper) and np.array_equal(lower, part[answers] == part)
    return int(lower.sum()), int(upper.sum())


def modal_hits(cue, labels):
    return sum(max(Counter(labels[cue == c]).values()) for c in set(cue))


def scene_details(i, values, reference, parts, initial_xy, meta):
    x, hist, plans, y, labels, contacts, states = values
    rgb = labels[0]
    digest = sha256(b''.join(v.tobytes() for v in values)).hexdigest()
    assert meta == dict(scene=str(i), digest=digest, contacts=','.join(map(str, contacts)),
                        classes=str(len(set(rgb)))), f'scene mismatch {i}'
    groups = dict(rgb=rgb, **{p: classes(parts[p]) for p in PARTS})
    r = dict(scene=i, contacted=int((contacts > 0).sum()))
    j, k = PAIRS
    # Maximal physical separation of two final states within a scene.
    for name, s in [('T', slice(2, 4)), ('agent', slice(0, 2))]:
        differences = np.linalg.norm(states[j, s] - states[k, s], axis=1)
        travel = np.linalg.norm(states[:, s] - reference[s], axis=1)
        r[name + '_spread'] = float(differences.max())
        r[name + '_min_travel'] = float(travel.min())
    angle = states[j, 4] - states[k, 4]
    r['T_angle_spread_deg'] = float(np.degrees(np.abs(np.arctan2(np.sin(angle), np.cos(angle)))).max())
    t, a = groups['T'], groups['agent']
    # Does the agent image agree exactly with the rounded position partition?
    same_pos = (states[j, :2].round() == states[k, :2].round()).all(1)
    assert np.array_equal(same_pos, a[j] == a[k])
    for name, g in groups.items():
        r[name + '_labels'] = digits(g)
        r[name + '_classes'] = len(set(g))
        r[name + '_modal'] = max(Counter(g).values())
        r[name + '_last_bit'] = modal_hits(np.array([s[-1] for s in PROGRAM]), g)
        r[name + '_given_agent'] = modal_hits(a, g)
    for name in PARTS:
        r[name + '_conflicts'] = conflicts(rgb, groups[name])
    mask = rgb[j] != rgb[k]
    for name, test in [('T_only', (t[j] != t[k]) & (a[j] == a[k])),
                       ('agent_only', (a[j] != a[k]) & (t[j] == t[k])),
                       ('both', (a[j] != a[k]) & (t[j] != t[k])),
                       ('neither', (a[j] == a[k]) & (t[j] == t[k]))]:
        r[name + '_pairs'] = int((mask & test).sum())
    r['same_rgb_pairs'] = int((~mask).sum())
    # Score without using T geometry, target indices as features or privileged states.
    origin = center(x[0])
    ends = np.stack([center(img) for img in y])
    for mode in ('ordered', 'pooled'):
        actions = plans[0]
        if mode == 'pooled':
            actions = np.broadcast_to(actions.mean(axis=1, keepdims=True), actions.shape)
            assert np.all(actions == actions[0])
        offset = displacement(hist, actions)
        if mode == 'ordered':
            # Audit only, neither the initial nor terminal state enters the selector.
            np.testing.assert_allclose(initial_xy + offset, states[:, :2], rtol=0, atol=1e-10)
        pred = origin + offset * (224 / 512)
        pick = np.argmin(((pred[:, None] - ends[None])**2).sum(-1), axis=1)
        r[mode + '_pd_answers'] = digits(rgb[pick])
        for name, g in groups.items():
            r[mode + '_pd_' + name] = int((g[pick] == g).sum())
    return r, groups


def frozen_scores(batch, models, base):
    """Reproduce original inference, then change only the retrieval candidates."""
    x, h, a, y, labels = confirm.batch([row[0][:5] for row in batch])
    full = np.concatenate((x.reshape(-1, 224, 224, 3), y.reshape(-1, 224, 224, 3)))
    for model, wm in models.items():
        emb = encode(wm, full, batch=8).numpy()
        pred, tgt = push.evaluate(wm, emb, h, a, labels)
        for bank in ('rgb', *PARTS):
            group = np.stack([row[2][bank] for row in batch])[:, None, :]
            if bank != 'rgb':
                # Exact duplicates share their first occurrence embedding.
                distinct = [(s, q) for s in range(len(batch)) for q in range(K)
                            if group[s, 0, q] == q]
                images = np.stack([batch[s][1][bank][q] for s, q in distinct])
                code = encode(wm, images, batch=8).numpy()
                index = {key: z for z, key in enumerate(distinct)}
                tgt = np.stack([[code[index[s, q]] for q in row] for s, row in
                                enumerate(group[:, 0])])[:, None, :, :]
            for row in push.measure(model, 'cpu', group, PROGRAM, pred, tgt):
                yield (base + row['scene'], model, row['mode']), bank, row


def archive(locked):
    primary = json.loads((locked / 'primary.json').read_text())
    def read(name):
        with (locked / name).open(newline='', encoding='utf-8') as f:
            return list(csv.DictReader(f))
    records = read('confirm.csv')
    meta = read('scene_hashes.csv')
    assert len(meta) == confirm.N and len(records) == confirm.N * len(MODELS) * len(MODES)
    lookup = {(int(r['scene']), r['model'], r['mode']): r for r in records}
    assert len(lookup) == len(records)
    for model, result in confirm.stats(records).items():
        for key in ('hits', 'pooled_hits', 'wins', 'ties', 'losses'):
            assert primary[model][key] == result[key]
    return meta, lookup


def run(locked, out, weights):
    if not __debug__:
        raise RuntimeError('Assertions required. Run without -O.')
    assert (confirm.N, confirm.SEED, confirm.BATCH, K) == (128, 2026122907, 8, 10)
    confirm.frozen_check()
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    meta, lookup = archive(locked)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ['scenes.csv', 'scores.csv', 'summary.json']):
        raise FileExistsError('Use a fresh output directory.')
    models = {m: WM(weights, m) for m in MODELS} if weights else {}
    scenes, scores, batch = [], {}, []
    start = perf_counter()
    for i, params in enumerate(designs(n=confirm.N, seed=confirm.SEED)):
        values, ref, parts = sample(*params)
        details, groups = scene_details(i, values, ref, parts, params[0][0], meta[i])
        scenes.append(details)
        for model in MODELS:
            for mode in MODES:
                key = i, model, mode
                raw = lookup[key]
                assert raw['labels'] == details['rgb_labels']
                answers = np.array(list(raw['answers']), dtype=int)
                rgb = groups['rgb']
                assert np.array_equal(answers, rgb[answers])
                hits = int((answers == rgb).sum())
                assert hits == int(raw['hits'])
                result = dict(scene=i, model=model, mode=mode, rgb_answers=raw['answers'], rgb=hits)
                for name in PARTS:
                    lo, hi = bounds(rgb, answers, groups[name])
                    result[name + '_lo'], result[name + '_hi'] = lo, hi
                scores[key] = result
        batch.append((values, parts, groups))
        if len(batch) == confirm.BATCH:
            for key, bank, row in frozen_scores(batch, models, i + 1 - len(batch)):
                if bank == 'rgb':
                    for field in ('answers', 'labels', 'hits', 'dot_sign'):
                        assert str(row[field]) == lookup[key][field], (key, field)
                else:
                    scores[key][bank + '_direct_answers'] = row['answers']
                    scores[key][bank + '_direct'] = row['hits']
            batch.clear()
            print('Verified', i + 1, 'scenes in', round(perf_counter() - start, 1), 's', flush=True)
    assert not batch and len(scenes) == confirm.N and len(scores) == len(lookup)
    records = list(scores.values())
    push.write(out / 'scenes.csv', scenes)
    push.write(out / 'scores.csv', records)
    totals = {k: sum(r[k] for r in scenes) for k in scenes[0]
              if k != 'scene' and not k.endswith(('_labels', '_answers', '_spread', '_deg', '_travel'))}
    distances = {k: np.percentile([r[k] for r in scenes], [0, 50, 100]).tolist()
                 for k in scenes[0] if k.endswith(('_spread', '_deg', '_travel'))}
    metrics = ['rgb', 'T_lo', 'T_hi', 'agent_lo', 'agent_hi']
    if models:
        metrics += ['T_direct', 'agent_direct']
    counts = {model: {mode: {k: sum(scores[i, model, mode][k] for i in range(confirm.N))
                              for k in metrics} for mode in MODES} for model in MODELS}
    summary = dict(verified_scenes=len(scenes), verified_rgb_replays=len(records) if models else 0,
                   totals=totals, min_median_max=distances, hits=counts)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(summary))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('locked', type=Path, help='Completed confirmation directory')
    parser.add_argument('out', type=Path, help='Fresh diagnostics directory')
    parser.add_argument('--weights', type=Path, help='Also replay RGB and score OOD target banks')
    args = parser.parse_args()
    run(args.locked, args.out, args.weights)
