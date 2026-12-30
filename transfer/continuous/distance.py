"""Minimum total variation to tie geometric and structured on the 2s quadrant test."""
import argparse
import csv
from fractions import Fraction
import json
from pathlib import Path
from math import tau
from verify import columns, integerize, PLANS, ROOT


def features(directory):
    with (directory/'endpoints.csv').open() as f:
        rows = {(r['plan'],int(r['ninths'])):r for r in csv.DictReader(f) if r['hold']=='4'}
    for target in ('source','gym'):
        def hit(plan,j,model):
            row = rows[plan,j]
            q = lambda k:int((float(row[k])%tau)/(tau/4))
            return int(q(target)==q(model))
        delta = [sum(hit(p,j,'geometric')-hit(p,j,'structured') for j in range(-7,8,2))
                 for p in PLANS]
        assert sum(delta)<0
        for tag in ('slot','prefix','moment','separate'):
            yield target+'_'+tag,tag,delta


def solve(directory):
    import numpy as np
    from scipy.optimize import linprog
    from laws import designs
    certificates = {}
    for key,tag,delta in features(directory):
        # Variables are the plan law x and positive deviations s >= x - uniform.
        A = np.vstack([designs()[tag],delta])
        b = A.mean(axis=1)
        b[-1] = 0.
        I = np.eye(252)
        out = linprog(np.repeat([0,1],252),A_ub=np.hstack([I,-I]),b_ub=np.ones(252)/252,
                      A_eq=np.hstack([A,np.zeros_like(A)]),b_eq=b,method='highs')
        assert out.success
        certificates[key] = [integerize(out.x[:252]),integerize(out.eqlin.marginals),
                             integerize(out.ineqlin.marginals)]
    (directory/'distance.json').write_text(json.dumps(certificates,separators=(',',':'))+'\n')


def verify(directory):
    proofs = json.loads((directory/'distance.json').read_text())
    for key,tag,delta in features(directory):
        (B,x),(D,d),(W,w) = proofs[key]
        col,n = columns(tag)
        assert B>0 and D>0 and W>0 and len(x)==len(w)==252 and len(d)==n+1
        assert min(x)>=0 and min(w)>=-W and max(w)<=0
        assert sum(x)==B and sum(v*t for v,t in zip(x,delta))==0
        errors = [0]*n
        price = 0
        for i,keys in enumerate(col):
            for k in keys:
                errors[k] += x[i]*252-B
            h = sum(d[k] for k in keys)
            price += h
            assert (h+d[n]*delta[i])*W+w[i]*D<=0
        assert not any(errors)
        primal = Fraction(sum(abs(252*v-B) for v in x),2*B*252)
        dual = Fraction(price,D*252)+Fraction(sum(w),W*252)
        assert primal==dual
        print(key,'TV to tie',primal,float(primal))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--directory',type=Path,default=ROOT)
    parser.add_argument('--solve',action='store_true',help='rebuild optimizer witnesses with SciPy')
    args = parser.parse_args()
    if args.solve:
        solve(args.directory)
    verify(args.directory)
