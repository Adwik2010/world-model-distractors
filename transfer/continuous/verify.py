"""Check discrete law extrema independently using exact arithmetic after label assignment."""
from collections import defaultdict
from fractions import Fraction
import csv
import itertools
import json
import math
from pathlib import Path
import argparse

ROOT = Path(__file__).resolve().parent
PLANS = sorted(''.join('1' if i in pos else '0' for i in range(10))
               for pos in itertools.combinations(range(10),5))


def integerize(values):
    q = [Fraction(float(v)).limit_denominator(1000000) for v in values]
    den = math.lcm(*(v.denominator for v in q))
    return [den,[int(v*den) for v in q]]


def convert(directory):
    import numpy as np
    with np.load(directory/'witnesses.npz',allow_pickle=False) as w:
        with (directory/'laws.csv').open() as f:
            proofs = {r['id']:[[integerize(w[r['id']+suffix][k]) for suffix in ('_x','_d')]
                              for k in range(2)]
                      for r in csv.DictReader(f) if r['metric'] in ('tol15','quadrant')}
    (directory/'proof.json').write_text(json.dumps(proofs,separators=(',',':'))+'\n')


def columns(mode):
    ids = []
    for p in PLANS:
        pre = p[:5]
        mom = sum(i for i,b in enumerate(p,1) if b=='1')
        keys = [(0,0)]+[(1,i) for i,b in enumerate(p) if b=='1']
        if mode in ('prefix','separate'):
            keys.append((2,pre))
        if mode in ('moment','separate'):
            keys.append((3,mom))
        if mode=='joint':
            keys.append((4,(pre,mom)))
        ids.append(keys)
    lookup = {k:i for i,k in enumerate(sorted(set(itertools.chain.from_iterable(ids))))}
    return [[lookup[k] for k in keys] for keys in ids],len(lookup)


def check_exact(proof,delta,mode):
    (B,x),(D,d) = proof
    assert len(x)==252 and B>0 and D>0 and sum(x)==B and min(x)>=0
    col,n = columns(mode)
    assert len(d)==n
    residual = [0]*n
    lower = 0
    for i,keys in enumerate(col):
        for key in keys:
            residual[key] += 252*x[i]-B
        price = sum(d[key] for key in keys)
        assert 8*price<=D*delta[i]
        lower += price
    assert all(t==0 for t in residual)
    value = Fraction(sum(x[i]*delta[i] for i in range(252)),B*8)
    assert value==Fraction(lower,252*D)
    return value


def verify(directory,endpoints):
    with endpoints.open() as f:
        data = {(r['plan'],int(r['ninths'])):r for r in csv.DictReader(f)
                if r['hold']=='4' and not r['plan'].startswith('u')}
    with (directory/'laws.csv').open() as f:
        rows = list(csv.DictReader(f))
    proofs = json.loads((directory/'proof.json').read_text())
    quadrant = lambda a: int((a%math.tau)/(math.pi/2))
    count = 0
    for row in rows:
        if row['metric'] not in ('tol15','quadrant'):
            continue
        def hit(r,m):
            x,y = float(r[m]),float(r[row['target']])
            if row['metric']=='tol15':
                return int(abs(math.remainder(x-y,math.tau))<=math.pi/12)
            return int(quadrant(x)==quadrant(y))
        diff = []
        for p in PLANS:
            obs = [data[p,v] for v in range(-7,8,2)]
            diff.append(sum(hit(r,row['left'])-hit(r,row['right']) for r in obs))
        assert abs(sum(diff)/2016-float(row['mean']))<1e-12
        for sign,key,proof in zip((1,-1),('min_gap','max_gap'),proofs[row['id']]):
            value = sign*check_exact(proof,[t*sign for t in diff],row['preserve'])
            assert abs(float(value)-float(row[key]))<1e-12
            if row['metric']=='quadrant' and row['left']=='geometric' and row['right']=='structured':
                print(row['target'],row['preserve'],key,value)
            count += 1
    assert len(proofs)==70 and count==140
    print(count,'exact primal-dual checks passed')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=ROOT)
    parser.add_argument('--input',type=Path,default=ROOT/'endpoints.csv')
    parser.add_argument('--convert',action='store_true',help='build proof.json from the LP witnesses (needs NumPy)')
    args = parser.parse_args()
    if args.convert:
        convert(args.directory)
    verify(args.directory,args.input)
