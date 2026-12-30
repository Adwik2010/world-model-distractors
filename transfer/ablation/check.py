"""Independent string-level checks and conditional assignment counts. Standard library only."""
import csv
import itertools
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
import statistics
import sys


def read(path):
    with path.open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))


def run(locked, out):
    scenes = read(out / 'scenes.csv')
    summary = json.loads((out / 'summary.json').read_text())
    key = lambda r: (int(r['scene']), r['model'], r['mode'])
    archive = {key(r): r for r in read(locked / 'confirm.csv')}
    scored = {key(r): r for r in read(out / 'scores.csv')}
    assert len(scenes) == 128 and len(scored) == 1536 and archive.keys() == scored.keys()
    groups = defaultdict(lambda: defaultdict(Counter))
    totals = defaultdict(Counter)
    tie = Counter()
    for index, scene in enumerate(scenes):
        assert int(scene['scene']) == index
        rgb, t, a = [scene[name + '_labels'] for name in ('rgb', 'T', 'agent')]
        assert len(set(rgb)) == len(set(zip(rgb, t, a)))  # zero conflicts in this archive
        for mode in ('ordered', 'pooled'):
            for i, pick in enumerate(map(int, scene[mode + '_pd_answers'])):
                same = [q for q in range(10) if a[q] == a[pick]]
                for name, lab in [('rgb', rgb), ('T', t)]:
                    tie[mode + '_' + name] += Fraction(sum(lab[q] == lab[i] for q in same), len(same))
    for (i, model, mode), r in archive.items():
        z = scored[i, model, mode]
        s = scenes[i]
        rgb, t, a = [s[name + '_labels'] for name in ('rgb', 'T', 'agent')]
        assert r['labels'] == rgb and z['rgb_answers'] == r['answers']
        for name, lab in [('rgb', rgb), ('T', t), ('agent', a)]:
            hits = sum(lab[k] == lab[int(q)] for k, q in enumerate(r['answers']))
            cols = ['rgb'] if name == 'rgb' else [name + '_lo', name + '_hi']
            for col in cols:
                assert int(z[col]) == hits
                totals[model, mode][col] += hits
            if name + '_direct' in z:
                d = sum(q == p for q, p in zip(z[name + '_direct_answers'], lab, strict=True))
                assert int(z[name + '_direct']) == d
                totals[model, mode][name + '_direct'] += d
        patterns = Counter()
        for (j, k), sign in zip(itertools.combinations(range(10), 2), r['dot_sign'], strict=True):
            assert (sign == 'x') == (rgb[j] == rgb[k])
            if sign == 'x':
                continue
            part = { (True, False): 'T_only', (False, True): 'agent_only',
                     (True, True): 'both', (False, False): 'neither'}[t[j] != t[k], a[j] != a[k]]
            groups[model, mode, part][i][sign] += 1
            patterns[part] += 1
        assert all(v == int(s[p + '_pairs']) for p, v in patterns.items())
        assert sum(patterns.values()) == int(r['all_pairs']) == 45 - int(s['same_rgb_pairs'])
    for (model, mode), values in totals.items():
        assert dict(values) == summary['hits'][model][mode]
    lines = []
    for (model, mode, part), by_scene in sorted(groups.items()):
        c = sum(by_scene.values(), Counter())
        rates = [d['+'] / d.total() for d in by_scene.values()]
        lines.append(dict(model=model, mode=mode, differing_parts=part, scenes=len(rates),
                          pairs=c.total(), wins=c['+'], ties=c['0'], losses=c['-'],
                          mean_scene_win_rate=round(statistics.mean(rates), 8)))
    with (out / 'pairs.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, list(lines[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(lines)
    print('All 1536 rows checked. Expected PD hits after randomizing among branches '
          'with the selected agent image:', {k: str(v) for k, v in tie.items()})


if __name__ == '__main__':
    run(Path(sys.argv[1]), Path(sys.argv[2]))
