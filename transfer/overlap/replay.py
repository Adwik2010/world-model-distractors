"""NumPy-only, image-level verification of the crossover, scores and uncertainty."""
import argparse
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
N, SEED, RESAMPLES = 128, 2026122920, 20000
Q = [2, 5, 3, 6]
# Ordering in render.npz is 10010, 01010, 10001, 01001.
SCHEDULE = ('10010', '01010', '10001', '01001')
FOILS = {'M': [1, 0, 3, 2], 'X': [3, 2, 1, 0]}


def check_lock(transfer):
    if not __debug__:
        raise RuntimeError('Run without -O')
    for f, h in json.loads((HERE / 'LOCK.json').read_text()).items():
        path = transfer / 'LOCK.json' if f == '../LOCK.json' else HERE / f
        assert hashlib.sha256(path.read_bytes()).hexdigest() == h, f
    for f, h in json.loads((transfer / 'LOCK.json').read_text()).items():
        assert hashlib.sha256((transfer / f).read_bytes()).hexdigest() == h, f
    schedule = [''.join('1' if k in pair else '0' for k in range(5))
                for pair in itertools.combinations(range(5), 2)]
    assert tuple(schedule[i] for i in Q) == SCHEDULE
    for key, order in FOILS.items():
        assert sorted(order) == list(range(4))
        for i, j in enumerate(order):
            assert order[j] == i and i != j
            if key == 'M':
                assert SCHEDULE[i][-3:] == SCHEDULE[j][-3:]
            else:
                assert SCHEDULE[i][-1] != SCHEDULE[j][-1]


def packed(rgb):
    return rgb.astype(np.int32) @ np.array([1, 256, 65536], dtype=np.int32)


def center(image, blue=True):
    mask = ((image[..., 2].astype(int) - image[..., 0]) > 100 if blue else
            ((image == (119, 136, 153)).all(-1) | (image == (143, 163, 184)).all(-1)))
    assert mask.any()
    return np.mean(np.nonzero(mask), axis=1)


def inspect(row, raw, i):
    """Re-derive eligibility from images, states and contacts independent of vary.py."""
    rgb, t, p = [packed(raw[key][i]) for key in ('rgb', 'T', 'agent')]
    state = raw['states'][i, Q, 2:5]
    for key, images in [('rgb', rgb), ('T', t), ('agent', p)]:
        labels = row[key + '_labels']
        for j, k in itertools.combinations(range(4), 2):
            assert np.array_equal(images[j], images[k]) == (labels[Q[j]] == labels[Q[k]])
    same_pose = np.array_equal(state[:2], state[2:])
    same_T = np.array_equal(t[:2], t[2:]) and not np.array_equal(t[0], t[1])
    last = np.array_equal(p[::2], p[1::2]) and not np.array_equal(p[0], p[2])
    distinct = len({a.tobytes() for a in rgb}) == 4
    contact = raw['contacts'][i].min() > 0
    tm, pm = t[0] != t[1], p[0] != p[2]
    dm = rgb[::2] != rgb[1::2]
    dx = rgb[:2] != rgb[:1:-1]
    dp = rgb[:2] != rgb[2:]
    disjoint = not (tm & pm).any() and (dm == tm).all() and (dx == (tm | pm)).all() and (dp == pm).all()
    exact = contact and same_pose and same_T and last and distinct and disjoint
    m0, m1 = dm.sum((1, 2))
    x0, x1 = dx.sum((1, 2))
    common = exact and m0 // 100 == x0 // 100
    checks = dict(contact=contact, same_pose=same_pose, same_T=same_T, last=last,
                  disjoint=disjoint, distinct=distinct, exact=exact, common=common,
                  m0=m0, m1=m1, x0=x0, x1=x1, pusher=pm.sum())
    for k, v in checks.items():
        assert int(row[k]) == int(v), (i, k)
    d = state[0] - state[1]
    trans = np.linalg.norm(d[:2])
    angle = abs(np.degrees(np.arctan2(np.sin(d[2]), np.cos(d[2]))))
    assert abs(float(row['translation']) - trans) < 1e-10
    assert abs(float(row['angle_deg']) - angle) < 1e-10
    if exact:
        assert m0 == m1 and x0 == x1 and x0 - m0 == pm.sum() > 0
        assert np.array_equal(state[FOILS['M']], state[FOILS['X']])
        assert np.array_equal(t[FOILS['M']], t[FOILS['X']])
        assert np.array_equal(p, p[FOILS['M']])
        assert all(not np.array_equal(p[j], p[k]) for j, k in enumerate(FOILS['X']))
        # Wrong candidate changes at the pusher mask exclusively.
        assert ((rgb[FOILS['M']] != rgb[FOILS['X']]) == pm).all()
    # Additional diagnostic, outside the protocol. It never alters eligibility.
    channels = (np.array_equal(rgb[:, tm], t[:, tm]) and
                np.array_equal(rgb[:, pm], p[:, pm]))
    return bool(exact), int(m0), int(x0), int(channels)


def decisions(i, raw, distances):
    y = raw['rgb'][i]
    start = center(raw['initial'][i])
    radii = {k: np.array([np.linalg.norm(center(image, k == 'blue') - start)
                          for image in y]) for k in ('blue', 'slate')}
    out, hits = {}, {}
    for arm, other in FOILS.items():
        margins = {}
        for key, net in [('A', 'push'), ('B', 'latent')]:
            d = distances[net][i]
            margins[key] = d[Q, [Q[j] for j in other]] - d[Q, Q]
        for key, slot, farther in [('blue', -1, '0'), ('slate', 0, '1')]:
            sign = np.array([1 if p[slot] == farther else -1 for p in SCHEDULE])
            r = radii[key]
            margins[key] = sign * (r - r[other])
        for key, margin in margins.items():
            hits[key, arm] = (1. + np.sign(margin)) / 2.
            out[key + '_' + arm] = hits[key, arm].mean()
            out[key + '_ties_' + arm] = int((margin == 0).sum())
    for key in ('A', 'B', 'blue', 'slate'):
        delta = hits[key, 'X'] - hits[key, 'M']
        for name, which in (('improved', delta > 0), ('worsened', delta < 0),
                            ('unchanged', delta == 0)):
            out[key + '_' + name] = int(which.sum())
        assert sum(out[key + '_' + k] for k in ('improved', 'worsened', 'unchanged')) == 4
    return out


def subsets(exact, m, x):
    delta = x - m
    yield 'primary', exact & (delta <= 64) & (10 * delta <= m)
    for cap in (0, 32, 48, 56, 64, 80):
        yield 'cap_' + str(cap), exact & (delta <= cap)
    yield 'all_exact', exact
    for width in (50, 64, 100, 128, 150, 200):
        yield 'bin_' + str(width), exact & (m // width == x // width)


def summarize(name, mask, cells):
    n = int(mask.sum())
    result = dict(subset=name, scenes=n, mass=4*n)
    gains = []
    for k in ('A', 'B', 'blue', 'slate'):
        scores = []
        for arm in ('M', 'X'):
            field = k + '_' + arm
            v = np.array([r[field] for r in cells])[mask]
            result[field] = round(float(v.mean()), 9) if n else 'undefined'
            scores.append(v)
        if k in ('A', 'B'):
            gains.append(scores[1] - scores[0])
    gains.append(gains[0] - gains[1])
    if n:
        draws = np.random.default_rng(SEED).integers(0, n, (RESAMPLES, n))
    for k, v in zip(('gain_A', 'gain_B', 'A_minus_B_gain'), gains):
        if n:
            lo, hi = np.quantile(v[draws].mean(1), [.025, .975])
            stats = [round(float(x), 9) for x in (v.mean(), lo, hi)]
        else:
            stats = ['undefined'] * 3
        result[k], result[k + '_lo'], result[k + '_hi'] = stats
    return result


def transitions(cells):
    """Additional descriptive, post-lock breakdown, preserving half-credit ties."""
    selected = [c for c in cells if c['primary']]
    rows = []
    for key in ('A', 'B', 'blue', 'slate'):
        r = dict(system=key, queries=4 * len(selected))
        for field in ('improved', 'worsened', 'unchanged', 'ties_M', 'ties_X'):
            r[field] = sum(c[key + '_' + field] for c in selected)
        for arm in ('M', 'X'):
            r['credit_' + arm] = sum(4 * c[key + '_' + arm] for c in selected)
        assert r['queries'] == r['improved'] + r['worsened'] + r['unchanged']
        if not r['ties_M'] and not r['ties_X']:
            assert r['credit_X'] - r['credit_M'] == r['improved'] - r['worsened']
        rows.append(r)
    return rows


def diagnostics(mask, distances, rows, cells):
    """Post-lock checks on the nominated subset. Never filter on these results."""
    if not mask.any():
        return []
    for key in ('m0', 'x0', 'pusher', 'translation', 'angle_deg'):
        x = np.array([float(r[key]) for r in rows])[mask]
        print(key, 'range and median', np.percentile(x, [0, 50, 100]))
    relative = np.array([float(r['pusher']) / float(r['m0']) if int(r['m0']) else 0.
                         for r in rows])[mask]
    print('relative increment', np.percentile(relative, [0, 50, 100]))
    print('exact scenes passing channel check', sum(c['channels'] for c in cells if c['exact']))
    any_flip = np.zeros(mask.sum(), dtype=bool)
    results = []
    draws = np.random.default_rng(SEED).integers(0, mask.sum(), (RESAMPLES, mask.sum()))
    pusher_only = [2, 3, 0, 1]
    for j, k in enumerate(pusher_only):
        assert (SCHEDULE[j][:2] == SCHEDULE[k][:2] and SCHEDULE[j][-1] != SCHEDULE[k][-1])
        assert pusher_only[k] == j
    for key, d in distances.items():
        d = d[mask]
        margins = [d[:, Q, [Q[j] for j in order]] - d[:, Q, Q] for order in FOILS.values()]
        m, x = margins
        any_flip |= (np.sign(m) != np.sign(x)).any(1)
        # A negative margin chooses the other row, which is later for a slot-1 query.
        late = np.array([-1, 1, -1, 1])
        # Same four correct images, same T in both candidates, pusher alone differs.
        margin = d[:, Q, [Q[j] for j in pusher_only]] - d[:, Q, Q]
        hits = (np.sign(margin) + 1.) / 2.
        credit = hits.mean(1)
        lo, hi = np.quantile(credit[draws].mean(1), [.025, .975])
        first, second = hits[:, :2], hits[:, 2:]
        r = dict(model=key, scenes=len(d), queries=hits.size,
                 changed_margins=int((m != x).sum()),
                 later_M=int((np.sign(m) == late).sum()),
                 later_X=int((np.sign(x) == late).sum()),
                 pusher_credit=float(hits.sum()), pusher_ties=int((margin == 0).sum()),
                 pusher_accuracy=round(float(credit.mean()), 9),
                 pusher_lo=round(float(lo), 9), pusher_hi=round(float(hi), 9),
                 both_correct=int(((first == 1) & (second == 1)).sum()),
                 one_correct=int((abs(first - second) == 1).sum()),
                 both_wrong=int(((first == 0) & (second == 0)).sum()))
        if not r['pusher_ties']:
            assert r['both_correct'] + r['one_correct'] + r['both_wrong'] == 2 * len(d)
            assert 2 * r['both_correct'] + r['one_correct'] == r['pusher_credit']
        results.append(r)
        print(r)
    if not any_flip.any():
        print('One-sided 95% upper limit on any transition per eligible scene',
              1 - .05 ** (1 / int(mask.sum())))
    return results


def table(path, rows, write):
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=list(rows[0]), lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    if write:
        with path.open('x', encoding='utf-8', newline='') as f:
            f.write(buf.getvalue())
    else:
        assert path.read_text() == buf.getvalue(), path


def run(out, transfer, write=False):
    check_lock(transfer)
    with (out / 'scenes.csv').open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == N and len({r['digest'] for r in rows}) == N
    with np.load(out / 'ordered_d.npz', allow_pickle=False) as data:
        distances = dict(data)
    assert set(distances) == {'push', 'latent'}
    for d in distances.values():
        assert d.shape == (N, 10, 10) and np.isfinite(d).all() and d.min() >= 0
    with np.load(out / 'render.npz', allow_pickle=False) as data:
        raw = dict(data)
    for key in ('rgb', 'agent', 'T'):
        assert raw[key].shape == (N, 4, 224, 224, 3) and raw[key].dtype == np.uint8
    assert raw['initial'].shape == (N, 224, 224, 3)
    assert raw['states'].shape == (N, 10, 7) and np.isfinite(raw['states']).all()
    assert raw['contacts'].shape == (N, 10)
    cells = []
    for i, row in enumerate(rows):
        assert int(row['scene']) == i
        exact, m, x, channels = inspect(row, raw, i)
        score = decisions(i, raw, distances)
        if exact:
            assert score['blue_M'] == .5
        cells.append(dict(scene=i, exact=int(exact), m=m, x=x, channels=channels, **score))
    exact = np.array([bool(c['exact']) for c in cells])
    m, x = [np.array([c[key] for c in cells]) for key in ('m', 'x')]
    selections = dict(subsets(exact, m, x))
    for i, c in enumerate(cells):
        c['primary'] = int(selections['primary'][i])
    estimates = [summarize(k, v, cells) for k, v in selections.items()]
    table(out / 'cells.csv', cells, write)
    table(out / 'sensitivity.csv', estimates, write)
    table(out / 'transitions.csv', transitions(cells), write)
    extra = diagnostics(selections['primary'], distances, rows, cells)
    if extra:
        table(out / 'diagnostics.csv', extra, write)
    print('Checked full and component pixels and all fixed pairings.', estimates[0])
    return estimates


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', nargs='?', type=Path, default=HERE / 'results')
    parser.add_argument('--transfer', type=Path, default=HERE.parent)
    parser.add_argument('--write', action='store_true')
    opt = parser.parse_args()
    run(opt.out, opt.transfer, opt.write)
