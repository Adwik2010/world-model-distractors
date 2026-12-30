"""Run with python -B test_fixed_switch.py."""
import itertools
from pathlib import Path
import tempfile
import unittest

from fixed_switch import F, METRICS, assignment, read_edges, solve, summarize, verify


class SwitchTests(unittest.TestCase):
    def test_paired(self):
        panel = read_edges(Path(__file__).with_name("example.csv"))
        rows = {r["metric"]: r for r in summarize(panel)}
        self.assertEqual(rows["A_gain"]["mass"], 2)
        for side in ("low", "high"):
            self.assertEqual(rows["A_gain"][side], "1/4")
            self.assertEqual(rows["B_gain"][side], "1/4")
            self.assertEqual(rows["gap_change"][side], "0")

    def test_disjoint(self):
        # No edge permitted by both tests, yet all four items can be used.
        a = F(1, 10**30)
        m = {("M", i, j): (0, 1) for i, j in [(0, 1), (2, 3)]}
        x = {("X", i, j): (a, 0) for i, j in [(0, 2), (1, 3)]}
        mass, values = solve({**m, **x})
        self.assertEqual((mass, values["gap_change", "low"]), (4, 4*(1+a)))

    def test_odd_cycle(self):
        tri = {(t, i, j): (1, 0) for t in "MX"
               for i, j in itertools.combinations(range(3), 2)}
        witness = []
        m, _ = solve(tri, lambda *r: witness.append(r))
        self.assertEqual((m, len(witness)), (3, 6*2*len(METRICS)))
        self.assertEqual({r[-1] for r in witness}, {F(1, 2)})

    def test_no_common_exposure(self):
        rows = summarize({0: {("M", 0, 1): (1, 0), ("X", 1, 2): (1, 0)}, 1: {}})
        self.assertTrue(all((r["mass"], r["low"], r["high"]) ==
                            (0, "undefined", "undefined") for r in rows))

    def test_malformed(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"input.csv"
            for row in ["0,M,a,a,1,0", "0,Y,a,b,1,0", "0,X,a,b,1,nan",
                        "0,M,a,b,0,1\n0,M,b,a,0,1", ",M,a,b,1,1", "0,X,a,b,1"]:
                path.write_text("scene,test,i,j,A,B\n"+row+"\n")
                with self.subTest(row=row), self.assertRaises(ValueError):
                    read_edges(path)
            path.write_text("metric,scenes,mass,low,high\nA_gain,1,1,1,1\n")
            with self.assertRaises(ValueError):
                verify([], path)
        with self.assertRaises(ValueError):
            assignment([{0: 1}, {0: 2}])

    def test_all_three_item_graphs(self):
        # Enumerate edge weights directly in half units, without assignment.
        pairs = list(itertools.combinations(range(3), 2))
        for mask in range(64):
            edges = {(t, i, j): (F(k, 4), F(1, k+1))
                     for k, (t, (i, j)) in enumerate(itertools.product("MX", pairs))
                     if mask >> k & 1}
            candidates = []
            for counts in itertools.product(range(3), repeat=len(edges)):
                use = {t: [0]*3 for t in "MX"}
                sums = {t: [0, 0] for t in "MX"}
                for ((t, i, j), (a, b)), w in zip(edges.items(), counts):
                    use[t][i] += w
                    use[t][j] += w
                    sums[t][0] += w*a
                    sums[t][1] += w*b
                if use["M"] != use["X"] or max(use["M"]) > 2:
                    continue
                (a, b), (c, d) = sums["M"], sums["X"]
                candidates.append((sum(use["M"])//2, (a,b,c,d,c-a,d-b,a-b,c-d,c-d-a+b)))
            m, values = solve(edges)
            self.assertEqual(m, max(k for k, _ in candidates))
            for metric, col in zip(METRICS, zip(*(v for k, v in candidates if k == m))):
                self.assertEqual(values[metric, "low"], min(col))
                self.assertEqual(values[metric, "high"], max(col))


if __name__ == "__main__":
    unittest.main()
