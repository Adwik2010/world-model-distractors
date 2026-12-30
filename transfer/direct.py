"""Independent direct LP on two frozen tables. Run with Python -B and SciPy."""
import csv
from collections import defaultdict
from fractions import Fraction as Q
from itertools import accumulate, combinations
from math import lcm
from pathlib import Path

from scipy.optimize import linprog
from scipy.sparse import csr_matrix

DATA = Path(__file__).resolve().parent / 'visual'


def matrix(rows, n):
    return csr_matrix(([v for r in rows for v in r.values()],
                       [i for r in rows for i in r],
                       [0] + list(accumulate(map(len, rows)))),
                      shape=(len(rows), n), dtype=int)


def scaled(values):
    # Reconstruct candidate rational witnesses. Their validity is checked exactly below.
    qs = {v: Q(float(v)).limit_denominator(10000) for v in set(values)}
    d = lcm(*(q.denominator for q in qs.values()))
    lookup = {v: int(q*d) for v, q in qs.items()}
    return [lookup[v] for v in values], d


def dot(row, vector):
    return sum(a*vector[i] for i, a in row.items())


def solve(n, objective, ub, eq):
    # Minimize c.x with x >= 0. Independently check feasibility and equality of
    # primal and dual objective using only Python arbitrary precision integers.
    A, b = zip(*ub)
    H, g = zip(*eq)
    c = [objective.get(i, 0) for i in range(n)]
    r = linprog(c, matrix(A, n), b, matrix(H, n), g, method='highs-ds')
    assert r.success, r.message
    x, dx = scaled(r.x)
    assert min(x) >= 0 and all(dot(row, x) <= rhs*dx for row, rhs in ub)
    assert all(dot(row, x) == rhs*dx for row, rhs in eq)
    y, dy = scaled([*r.ineqlin.marginals, *r.eqlin.marginals])
    assert max(y[:len(ub)]) <= 0
    lhs = [0]*n
    dual = 0
    for yi, (row, rhs) in zip(y, ub+eq, strict=True):
        dual += yi*rhs
        for i, a in row.items():
            lhs[i] += yi*a
    assert all(v <= ci*dy for v, ci in zip(lhs, c))
    assert dot(objective, x)*dy == dual*dx
    return x, dx


def panel(name):
    with (DATA / (name+'_two.csv')).open(newline='') as stream:
        records = list(csv.DictReader(stream))
    scenes, images, ids = defaultdict(list), {}, set()
    for i, r in enumerate(records):
        s = r['scene']
        scenes[s].append(i)
        assert (s, r['id']) not in ids
        ids.add((s, r['id']))
        attr = r['group'], r['target'], r['bit']
        assert images.setdefault((s, r['image']), attr) == attr
        assert r['view'] == r['id'][-2:] and r['bit'] == r['id'][-1:]

    # M, X edge columns. K counts both symmetric queries per M edge.
    cap, balance = [{} for _ in records], [{} for _ in records]
    banks = defaultdict(lambda: [{}, {}])
    K, E2, unequal = {}, {}, {}
    n = 0
    for scene, items in scenes.items():
        for i, j in combinations(items, 2):
            a, b = records[i], records[j]
            if a['group'] == b['group'] and a['target'] != b['target']:
                K[n] = 2
                if a['view'] != b['view']:
                    unequal[n] = 2
                bank = tuple(sorted((a['image'], b['image'])))
                assert bank[0] != bank[1]
                for k in (i, j):
                    r = records[k]
                    cap[k][n] = balance[k][n] = 1
                    banks[scene, bank, r['view']][bank.index(r['image'])][n] = 1
                n += 1
            if a['bit'] != b['bit']:
                balance[i][n] = balance[j][n] = -1
                n += 1

    ub = [(r, 1) for r in cap]
    eq = [(r, 0) for r in balance]
    # Error at each visible input is the smaller endpoint marginal.
    for sides in banks.values():
        E2[n] = 2
        for side in sides:
            ub.append(({n: 1, **{i: -1 for i in side}}, 0))
        n += 1
    print(name, len(scenes), 'scenes', len(records), 'items', len(K), 'M',
          n-len(K)-len(E2), 'X', len(E2), 'visible inputs')

    def maximize(u, v, mass=None):
        # Maximize u*K + v*(twice Bayes error); K and E2 columns are disjoint.
        obj = {**{i: -2*u for i in K}, **{i: -2*v for i in E2}}
        fix = [] if mass is None else [({i: a*mass.denominator for i, a in K.items()},
                                        mass.numerator)]
        x, d = solve(n, obj, ub, eq+fix)
        actual = sum(min(dot(row, x) for row in pair) for pair in banks.values())
        if v > 0:
            assert dot(E2, x) == 2*actual
        return Q(dot(K, x), d), Q(2*actual, d)

    def hull(left, right):
        k1, e1 = left
        k2, e2 = right
        slope = (e2-e1)/(k2-k1)
        u, v = -slope.numerator, slope.denominator
        k, e = maximize(u, v)
        gap = u*(k-k1) + v*(e-e1)
        assert gap >= 0
        if gap == 0:
            print('global support:', u, '* K +', v, '* 2E <=', u*k1+v*e1)
            return [left, right]
        assert k1 < k < k2
        return hull(left, (k, e))[:-1] + hull((k, e), right)

    limit, _ = maximize(1, 0)
    knots = hull((Q(0), Q(0)), maximize(0, 1, limit))
    print('recovered knots', [(str(k), str(e)) for k, e in knots])
    for k in sorted({k for k, _ in knots} | {Q(100), Q(201, 2), limit-1}):
        _, e = maximize(0, 1, k)
        assert e == next(a+(k-i)*(b-a)/(j-i) for (i, a), (j, b)
                         in zip(knots, knots[1:]) if i <= k <= j)
        print('K', k, '2E', e, 'C', 1-e/(2*k) if k else 'undefined')

    # Can cancellation place *any* unequal-view mass in a chance-optimal design?
    fair = {**K, **{i: -2 for i in E2}}
    chance = knots[1][0]
    fix = ({i: a*chance.denominator for i, a in K.items()}, chance.numerator)
    x, d = solve(n, {i: -2 for i in unequal}, ub+[(fair, 0)], eq+[fix])
    assert all(dot(a, x) == dot(b, x) for a, b in banks.values())
    print('max unequal-view query mass at chance limit', Q(dot(unequal, x), d))
    return knots


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions must be enabled')
    for name, published in [('first', [(0, 0), (50, 50), (238, 144), (240, 144)]),
                            ('second', [(0, 0), (60, 60), (272, 166), (276, 166)])]:
        assert panel(name) == published
    print('All exact certificate and agreement checks passed.')
