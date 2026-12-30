"""Exact bounds for switching two-choice tests at equal per-item exposure."""
import argparse
import csv
from collections import Counter, defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import lcm
import sys

METRICS = ("A_within", "B_within", "A_cross", "B_cross", "A_gain",
           "B_gain", "within_gap", "cross_gap", "gap_change")


def assignment(cost):
    """Minimum cost permutation. Sparse cost[i][j], absent means forbidden."""
    n = len(cost)
    # Hungarian augmentations. Column n is a temporary root.
    u, v, owner = [0]*n, [0]*(n+1), [-1]*(n+1)
    for row in range(n):
        owner[n] = row
        j, tree, distance, pred = n, set(), {}, {}
        while owner[j] != -1:
            tree.add(j)
            i = owner[j]
            for k, c in cost[i].items():
                if k in tree:
                    continue
                d = c - u[i] - v[k]
                if k not in distance or d < distance[k]:
                    distance[k], pred[k] = d, j
            if not distance:
                raise ValueError("no feasible assignment")
            j = min(distance, key=distance.get)
            step = distance.pop(j)
            for k in tree:
                u[owner[k]] += step
                v[k] -= step
            for k in distance:
                distance[k] -= step
        while j != n:
            owner[j] = owner[pred[j]]
            j = pred[j]
    # Exact dual feasibility and tightness certify minimum cost.
    arcs = [(owner[j], j) for j in range(n)]
    if (sorted(owner[:n]) != list(range(n))
            or any(u[i]+v[j] > c for i, r in enumerate(cost) for j, c in r.items())
            or any(u[i]+v[j] != cost[i][j] for i, j in arcs)):
        raise ArithmeticError("assignment certificate failed")
    return arcs


def components(test, a, b):
    m, x = int(test == "M"), int(test == "X")
    return (m*a, m*b, x*a, x*b, (x-m)*a, (x-m)*b,
            m*(a-b), x*(a-b), (x-m)*(a-b))


def solve(edges, emit=None):
    """One scene. Keys (test, first, second), values (mean A, mean B)."""
    names = sorted({i for _, a, b in edges for i in (a, b)})
    n = len(names)
    index = {s: i for i, s in enumerate(names)}
    scale = lcm(*(s.denominator for pair in edges.values() for s in pair))
    scores = {}
    for (t, i, j), (a, b) in edges.items():
        offset = n if t == "X" else 0
        p, q = index[i]+offset, index[j]+offset
        if t not in ("M", "X") or p == q or (p, q) in scores:
            raise ValueError("invalid or duplicate edge")
        scores[p, q] = scores[q, p] = components(t, int(a*scale), int(b*scale))
    mass, bounds = None, {}
    for k, metric in enumerate(METRICS):
        for side, sign in (("low", 1), ("high", -1)):
            vals = {e: sign*s[k] for e, s in scores.items()}
            upper = max(vals.values(), default=0)
            penalty = 1 + 2*n*(upper - min(vals.values(), default=0))
            cost = [{(i+n) % (2*n): penalty} for i in range(2*n)]
            for (p, q), value in vals.items():
                cost[p][q] = value - upper
            selected = [(p, q) for p, q in assignment(cost) if (p, q) in scores]
            incidence = Counter(i for arc in selected for i in arc)
            m = sum(p < n for p, q in selected)
            if (len(selected) != 2*m or mass not in (None, m)
                    or any(incidence[i] != incidence[i+n] or incidence[i] > 2
                           for i in range(n))):
                raise ArithmeticError("unequal exposures or inconsistent mass")
            mass = m
            bounds[metric, side] = F(sum(scores[e][k] for e in selected), scale)
            if emit:
                for (p, q), count in sorted(Counter(tuple(sorted(e)) for e in selected).items()):
                    emit(metric, side, "M" if p < n else "X", names[p % n],
                         names[q % n], F(count, 2))
    return mass, bounds


def summarize(panel, emit=None):
    total, active, sums = 0, 0, Counter()
    for scene, edges in panel.items():
        mass, bounds = solve(edges, (lambda *r: emit(scene, *r)) if emit else None)
        active += int(mass > 0)
        total += mass
        sums.update(bounds)
    def mean(name, side):
        return str(sums[name, side]/total) if total else "undefined"
    return [dict(metric=k, scenes=active, mass=total, low=mean(k, "low"),
                 high=mean(k, "high")) for k in METRICS]


def read_edges(path):
    panel = defaultdict(dict)
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = csv.reader(f)
        if next(rows, []) != ["scene", "test", "i", "j", "A", "B"]:
            raise ValueError("expected scene,test,i,j,A,B")
        for row in rows:
            if len(row) != 6 or any(not x.strip() or x != x.strip() for x in row):
                raise ValueError(f"bad row at line {rows.line_num}")
            scene, t, i, j, a, b = row
            key = (t, min(i, j), max(i, j))
            if t not in ("M", "X") or i == j or key in panel[scene]:
                raise ValueError(f"bad test, loop or duplicate at line {rows.line_num}")
            panel[scene][key] = (F(a), F(b))
    if not panel:
        raise ValueError("empty panel")
    return panel


def pusht(scenes, distances):
    import numpy as np
    with open(scenes, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    with np.load(distances, allow_pickle=False) as data:
        matrices = [data[k] for k in ("push", "latent")]
    if not rows or any(d.shape != (len(rows), 10, 10) or not np.isfinite(d).all()
                       for d in matrices):
        raise ValueError("invalid distance panel")
    last = [4 in pair for pair in combinations(range(5), 2)]
    panel = {}
    for s, r in enumerate(rows):
        t, u, rgb = (r[k] for k in ("T_labels", "agent_labels", "rgb_labels"))
        if r["scene"] != str(s) or any(len(z) != 10 for z in (t, u, rgb)):
            raise ValueError(f"bad index or labels at scene {s}")
        edges = panel[s] = {}
        for i, j in combinations(range(10), 2):
            cross = last[i] != last[j]
            if cross and (u[i] == u[j] or t[i] == t[j]):
                raise ValueError(f"final bit assumption fails at {s},{i},{j}")
            if not cross and (u[i] != u[j] or t[i] == t[j]):
                continue
            if rgb[i] == rgb[j]:
                raise ValueError(f"same RGB answer at {s},{i},{j}")
            values = []
            for d in matrices:
                if d[s,i,i] == d[s,i,j] or d[s,j,j] == d[s,j,i]:
                    raise ValueError(f"distance tie at {s},{i},{j}")
                values.append(F(int(d[s,i,i] < d[s,i,j]) + int(d[s,j,j] < d[s,j,i]), 2))
            edges["X" if cross else "M", i, j] = tuple(values)
    return panel


def verify(report, path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["metric"] in METRICS]
    expected = {r["metric"]: r for r in rows}
    if len(rows) != len(METRICS) or set(expected) != set(METRICS):
        raise ValueError("missing or duplicate reference metrics")
    for r in report:
        if {k: str(v) for k, v in r.items()} != expected[r["metric"]]:
            raise ValueError(f"reference mismatch for {r['metric']}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("edges", nargs="?", help="scene,test,i,j,A,B CSV")
    source.add_argument("--pusht", nargs=2, metavar=("SCENES", "DISTANCES"))
    p.add_argument("--witness", help="write extremizing edge weights to a new CSV")
    p.add_argument("--verify", help="check nine rows of a reference switch.csv")
    a = p.parse_args()
    panel = pusht(*a.pusht) if a.pusht else read_edges(a.edges)
    if a.witness:
        with open(a.witness, "x", newline="", encoding="utf-8") as f:
            w = csv.writer(f, lineterminator="\n")
            w.writerow(["scene", "metric", "bound", "test", "i", "j", "weight"])
            report = summarize(panel, lambda *row: w.writerow(row))
    else:
        report = summarize(panel)
    if a.verify:
        verify(report, a.verify)
        print("Verified all nine metrics.", file=sys.stderr)
    print(f"Active scenes {report[0]['scenes']}/{len(panel)}", file=sys.stderr)
    out = csv.DictWriter(sys.stdout, fieldnames=report[0], lineterminator="\n")
    out.writeheader()
    out.writerows(report)


if __name__ == "__main__":
    main()
