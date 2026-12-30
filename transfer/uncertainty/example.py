"""Exact four-query example and check against the generic exposure solver."""
import argparse
import sys
from fractions import Fraction as F
from pathlib import Path

HERE = Path(__file__).resolve().parent


def cross(t):
    # M: ab=cd=1. Equal X degrees force ac=bd=t and ad=bc=1-t.
    if not 0 <= t <= 1:
        raise ValueError("infeasible design")
    a, b = (1 + t) / 2, t
    return dict(A_cross=a, B_cross=b, cross_gap=a-b)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parent)
    args = parser.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    from utility import fixed_switch as fs
    assert cross(F(1, 4)) == dict(A_cross=F(5, 8), B_cross=F(1, 4), cross_gap=F(3, 8))
    # All three objectives are affine, so testing t=0,1 is exhaustive.
    lo, hi = cross(F(0)), cross(F(1))
    solved = fs.summarize(fs.read_edges(HERE / "four.csv"))
    for row in solved:
        key = row["metric"]
        if key in lo:
            assert row["mass"] == 4
            assert sorted((lo[key], hi[key])) == [F(row["low"]), F(row["high"])]
            print(key, row["low"], row["high"])
