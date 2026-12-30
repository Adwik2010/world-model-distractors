"""Recompute pairing extrema, cluster bootstrap, frontier and contact attrition."""
import argparse
import csv
import sys
from fractions import Fraction as F
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLANS = [''.join(str(int(i in pair)) for i in range(5))
         for pair in combinations(range(5), 2)]
SEEDS = (2026122907, 2026122911, 2026122917)
NBOOT = 10_000
BOOT_SEED = 2026122920


def read(path):
    with path.open(encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as dest:
        w = csv.DictWriter(dest, list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


def suffix2(panel):
    return {s: {(t, i, j): score for (t, i, j), score in edges.items()
                if t == 'X' or PLANS[i][-2:] == PLANS[j][-2:]}
            for s, edges in panel.items()}


def tradeoff(p, scenes, frontier, out):
    items = [dict(scene=r['scene'], id=name, image=r['rgb_labels'][i],
                  group=r['agent_labels'][i], target=r['T_labels'][i],
                  bit=name[-1], view=name[-2:])
             for r in scenes for i, name in enumerate(PLANS)]
    # Eligibility depends only on displayed identities within each scene. A
    # repeated answer may still be compatible with several query summaries.
    cells = {}
    for r in items:
        cells.setdefault((r['scene'], r['image']), []).append(r)
    def count_conflicts(key):
        return sum(len({r[key] for r in rows}) > 1 for rows in cells.values())
    conflicts = {key: count_conflicts(key) for key in ('group', 'target', 'bit')}
    if any(conflicts.values()):
        raise ValueError(f'panel {p} image class conflict {conflicts}')
    out['image_cells'].append(dict(panel=p, scenes=len(scenes), items=len(items),
            cells=len(cells), repeated_cells=sum(len(v)>1 for v in cells.values()),
            group_conflicts=conflicts['group'], target_conflicts=conflicts['target'],
            bit_conflicts=conflicts['bit'], two_flag_conflicts=count_conflicts('view')))
    points = frontier.curve(items)
    for k, s in points:
        out['vertices'].append(dict(panel=p, mass=k, protected=s,
                                    min_ceiling=str(frontier.accuracy(points, k)) if k else 'undefined'))
    for k in range(1, points[-1][0] + 1):
        v = frontier.accuracy(points, k)
        out['curve'].append(dict(panel=p, mass=k, protected=float(2*k*(1-v)),
                                 min_ceiling=float(v), coverage=k/len(items)))
    return max(k for k, s in points if k == s), points[-1][0]


def bootstrap(p, flags, panel, fs, draws, out):
    # Solve every scene at maximum common mass, then both ends of each objective.
    keys = [(m, side) for m in fs.METRICS for side in ('low', 'high')]
    data = []
    for i in range(len(panel)):
        mass, bounds = fs.solve(panel[i])
        nums = [2*bounds[key] for key in keys]
        if any(s.denominator != 1 for s in nums):
            raise ArithmeticError('expected half-integer score numerators')
        data.append([mass] + list(map(int, nums)))
    a = np.array(data, dtype=np.int64)
    original = a.sum(axis=0)
    # Exact block optimization. Copying a scene duplicates its independent
    # feasible set. Both optimal mass and each extreme numerator add over blocks.
    # Draws contain all scene types including those contributing zero mass.
    totals = np.array([np.bincount(ids, minlength=len(a)) @ a for ids in draws])
    # Uncached check. New IDs for each copy so a repeated scene is not collapsed.
    slow = fs.summarize({k: panel[i] for k, i in enumerate(draws[0])})
    for j, (metric, side) in enumerate(keys, 1):
        row = slow[(j - 1) // 2]
        assert row['mass'] == totals[0, 0] and row['metric'] == metric
        val = str(F(int(totals[0, j]), 2*row['mass'])) if row['mass'] else 'undefined'
        assert row[side] == val
    ok = totals[:, 0] > 0
    for j, (metric, side) in enumerate(keys, 1):
        num = int(original[j])
        den = 2 * int(original[0])
        if ok.any():
            lo, hi = np.quantile(totals[ok, j] / (2*totals[ok, 0]), [.025, .975])
        else:
            lo, hi = 'undefined', 'undefined'
        out['bootstrap'].append(dict(panel=p, flags=flags, metric=metric, side=side,
              estimate=num/den if den else 'undefined', lo95=lo, hi95=hi,
              exact=str(F(num, den)) if den else 'undefined',
              mass=int(original[0]), active=np.count_nonzero(a[:, 0]), draws=len(draws),
              zero_mass=int((~ok).sum()), seed=BOOT_SEED+p))
    return a[:, 0]


def attrition(p, rows, masses, strict, out):
    one, two = masses
    assert np.all(two <= one)
    for i, r in enumerate(rows):
        assert int(r['panel']) == p and int(r['scene']) == i and int(r['seed']) == SEEDS[p-1]
        r['mass1'], r['mass2'] = one[i], two[i]
        r['status'] = 'retained' if two[i] else 'lost' if one[i] else 'ineligible'
        for bit in '01':
            r['M2_pairs_end' + bit] = sum(t == 'M' and PLANS[j][-1] == bit
                                          for t, j, k in strict[i])
        # A common design exists iff both bit classes have an allowed M edge,
        # since every X edge across the two classes is available.
        assert bool(two[i]) == bool(r['M2_pairs_end0'] and r['M2_pairs_end1'])
        out['scene_contacts'].append(r)
    for status in ('ineligible', 'lost', 'retained'):
        g = [r for r in rows if r['status'] == status]
        if not g:
            continue
        def stat(key, fun=np.median):
            return round(float(fun([abs(float(r[key])) for r in g])), 4)
        out['contacts'].append(dict(panel=p, status=status, scenes=len(g),
             mass1=sum(r['mass1'] for r in g), mass2=sum(r['mass2'] for r in g),
             median_abs_start=stat('offset'), median_abs_contact=stat('contact_x'),
             median_abs_oblique_deg=stat('heading_deg'), median_rotation_span_deg=stat('angle_span_deg'),
             median_contact_points=stat('contact_points'),
             no_idle_pair=sum(not r['M2_pairs_end0'] for r in g),
             no_pulse_pair=sum(not r['M2_pairs_end1'] for r in g),
             outer30=sum(abs(float(r['contact_x'])) >= 30 for r in g),
             outer40=sum(abs(float(r['contact_x'])) >= 40 for r in g),
             left=sum(float(r['contact_x']) < 0 for r in g)))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=HERE.parent, help='transfer directory')
    ap.add_argument('--third', type=Path, help='default ROOT/third')
    ap.add_argument('--out', type=Path, help='write fresh tables here instead of checking saved tables')
    ap.add_argument('--first-two', action='store_true')
    args = ap.parse_args()
    if args.out:
        args.out.mkdir(exist_ok=True, parents=True)
    sys.path.insert(0, str(args.root.resolve()))
    from utility import fixed_switch as fs, frontier

    sources = [(args.root/'ablation'/'results', args.root, args.root/'visual'),
               (args.root/'replication',)*3]
    if not args.first_two:
        sources.append((args.third or args.root/'third',)*3)
    out = {name: [] for name in ('vertices', 'curve', 'bootstrap', 'contacts', 'scene_contacts', 'image_cells')}
    contact = read(HERE/'geometry.csv')
    for p, (labels, distances, report) in enumerate(sources, 1):
        scenes = read(labels/'scenes.csv')
        assert len(scenes) == 128
        panel = fs.pusht(labels/'scenes.csv', distances/'ordered_d.npz')
        if p <= 2:
            fs.verify(fs.summarize(panel), report/'switch.csv')
        k2, k1 = tradeoff(p, scenes, frontier, out)
        draws = np.random.default_rng(BOOT_SEED+p).integers(0, len(scenes), (NBOOT, len(scenes)))
        strict = suffix2(panel)
        masses = [bootstrap(p, flags, edges, fs, draws, out)
                  for flags, edges in enumerate((panel, strict), 1)]
        assert [sum(v) for v in masses] == [k1, k2]
        rows = [r for r in contact if int(r['panel']) == p]
        assert len(rows) == len(scenes)
        attrition(p, rows, masses, strict, out)
        print('panel', p, 'common mass', k1, 'two-flag mass', k2, flush=True)
    for name, rows in out.items():
        if args.out:
            write(args.out / (name + '.csv'), rows)
        else:
            saved = read(HERE / (name + '.csv'))
            if args.first_two:
                saved = [r for r in saved if int(r['panel']) <= 2]
            assert saved == [{k: str(v) for k, v in r.items()} for r in rows], name
    print('Wrote audit tables.' if args.out else 'Verified all audit tables.')


if __name__ == '__main__':
    main()
