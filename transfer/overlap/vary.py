"""Development-only, simulator-only, four-query PushT crossover.

Use beside transfer/confirm.py or put transfer on PYTHONPATH. No model imports.
"""
import argparse
import csv
import math
from pathlib import Path
import numpy as np

from arena.build import Arena, DT, PROGRAM, Vec2d, designs

# Layout [first pulse in slot 1 or 2] x [second pulse in slot 4 or 5].
# These indices address simulator output only. Never send them to a predictor.
A, B, C, D = QUERIES = tuple(list(PROGRAM).index(p) for p in
                              ('10010', '01010', '10001', '01001'))
M = ((A, B), (C, D))
X = ((A, D), (B, C))
SAME_T = ((A, C), (B, D))


class Servo(Arena):
    """One-step moving-average velocity servo and a coasting rigid T."""
    def reset(self, *args, **kwargs):
        super().reset(*args, **kwargs)
        self.space.damping = .1
        self.previous = Vec2d(0., 0.)
        return self.state()

    def step(self, dxdy):
        u = Vec2d(*map(float, dxdy))
        for _ in range(10):
            self.agent.velocity = 400. * (.5 * u + .5 * self.previous)
            self.previous = u
            self.space.step(DT)
        return self.state()


def classes(images):
    first = {}
    return np.array([first.setdefault(x.tobytes(), j) for j, x in enumerate(images)])


def sample(init, h, plans):
    """Return (confirm.sample-compatible tuple, dict of isolated targets)."""
    ref = Servo()
    ref.reset(*init)
    x = [ref.rgb()]
    for segment in h:
        ref.execute(segment)
        x.append(ref.rgb())
    assert ref.contacts == 0
    y, states, contacts, blocks, agents = [], [], [], [], []
    assert plans[0].shape == (10, 5, 2)
    flags = np.array([[float(c) for c in p] for p in PROGRAM])
    assert np.array_equal(plans[0], flags[:, :, None] * plans[0, 0, 0])
    for command in plans[0]:
        env = Servo()
        env.reset(*init)
        env.execute(h.reshape(10, 2))
        assert np.array_equal(env.state(), ref.state()) and env.contacts == 0
        states.append(env.execute(command))
        y.append(env.rgb())
        contacts.append(env.contacts)
        circle, = env.agent.shapes
        env.space.remove(circle)
        blocks.append(env.rgb())
        env.space.add(circle)
        env.space.remove(*env.polys)
        agents.append(env.rgb())
        assert np.array_equal(env.state(), states[-1])
    values = (np.stack(x), h, plans[:1], np.stack(y), classes(y)[None],
              np.asarray(contacts), np.stack(states))
    return values, dict(T=np.stack(blocks), agent=np.stack(agents))


def changed(array, i, j):
    return np.any(array[i] != array[j], axis=-1)


def sep(states, i, j):
    d = states[i] - states[j]
    return np.linalg.norm(d[2:4]), abs(math.degrees(math.remainder(d[4], math.tau)))


def audit(values, parts, width=100):
    """Audit exact T and disjoint pusher contribution before optional RGB bins."""
    y, contacts, states = values[3], values[5], values[6]
    same_pose = all(np.array_equal(states[i, 2:5], states[j, 2:5])
                    for i, j in SAME_T)
    t, p = classes(parts['T']), classes(parts['agent'])
    same_targets = t[A] == t[C] and t[B] == t[D] and t[A] != t[B]
    last_bit = p[A] == p[B] and p[C] == p[D] and p[A] != p[C]
    tm = changed(parts['T'], A, B)
    pm = changed(parts['agent'], A, C)
    diffs = [changed(y, i, j) for i, j in M + X]
    disjoint = (not np.any(tm & pm) and
                all(np.array_equal(z, tm) for z in diffs[:2]) and
                all(np.array_equal(z, tm | pm) for z in diffs[2:]) and
                all(np.array_equal(changed(y, i, j), pm) for i, j in SAME_T))
    distinct = len(set(values[4][0, list(QUERIES)])) == 4
    exact = (min(contacts) > 0 and same_pose and same_targets and last_bit
             and disjoint and distinct)
    pixels = [int(mask.sum()) for mask in diffs]
    distances = [sep(states, i, j) for i, j in M + X]
    if exact:
        assert all(d == distances[0] for d in distances)
        assert pixels[0] == pixels[1] and pixels[2] == pixels[3]
        assert pixels[2] - pixels[0] == pm.sum() > 0
    common = exact and min(pixels) // width == max(pixels) // width
    return dict(contact=int(min(contacts) > 0), same_pose=int(same_pose),
                same_T=int(same_targets), last=int(last_bit), disjoint=int(disjoint),
                distinct=int(distinct), exact=int(exact), common=int(common),
                m0=pixels[0], m1=pixels[1], x0=pixels[2], x1=pixels[3],
                pusher=int(pm.sum()), translation=distances[0][0],
                angle_deg=distances[0][1])


def pilot(n, seed, out):
    if not (7000 <= seed < 8000 and 0 < n <= 64):
        raise ValueError('Development only. Use seeds 7000–7999 and n <= 64.')
    rows = [dict(seed=seed, scene=i, **audit(*sample(*params)))
            for i, params in enumerate(designs(n, seed))]
    if out is not None:
        with out.open('x', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for key in ('contact', 'same_pose', 'same_T', 'last', 'disjoint', 'distinct',
                'exact', 'common'):
        print(key, sum(r[key] for r in rows), '/', n)
    for key in ('m0', 'x0', 'pusher', 'translation', 'angle_deg'):
        vals = [r[key] for r in rows if r['exact']]
        if vals:
            print(key, min(vals), np.median(vals), max(vals))
    for width in (50, 64, 100, 128, 150, 200):
        count = sum(r['exact'] and r['m0']//width == r['x0']//width for r in rows)
        print('bin width', width, 'mass', 4*count, '/', 10*n)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=24)
    parser.add_argument('--seed', type=int, default=7003)
    parser.add_argument('--out', type=Path)
    opt = parser.parse_args()
    pilot(opt.n, opt.seed, opt.out)
