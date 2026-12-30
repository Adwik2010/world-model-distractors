"""Post hoc LP sensitivity to schedule distributions at two seconds."""
import argparse
import itertools
from pathlib import Path
import time
import numpy as np
from scipy.optimize import linprog
from score import ROOT, MODELS, read, sectors, absdiff, WIDTH, save

PLANS = [''.join(z) for z in itertools.product('01',repeat=10) if z.count('1')==5]


def designs():
    bits = np.array([list(map(int,p)) for p in PLANS])
    prefix = [p[:5] for p in PLANS]
    moment = bits@np.arange(1,11)
    encode = lambda seq: np.array([[v==k for v in seq] for k in sorted(set(seq))],float)
    B = np.vstack([np.ones(252),bits.T])
    P = encode(prefix)
    M = encode(list(moment))
    J = encode(list(zip(prefix,moment)))
    return dict(slot=B,prefix=np.vstack([B,P]),moment=np.vstack([B,M]),
                separate=np.vstack([B,P,M]),joint=np.vstack([B,J]))


def solve(A,b,c):
    res = linprog(c,A_eq=A,b_eq=b,method='highs')
    assert res.success
    x,d = res.x,res.eqlin.marginals
    # Any dual excess can be subtracted from the multiplier on sum(x) = 1.
    lower = d@b - max(0,(d@A-c).max())
    assert x.min()>=-1e-10 and abs(A@x-b).max()<1e-9 and abs(lower-c@x)<1e-9
    return float(c@x),x,d


def main(endpoints,directory):
    rows = {(r['plan'],int(r['ninths'])):r for r in read(endpoints)
            if int(r['hold'])==4 and not r['plan'].startswith('u')}
    arr = {k:np.array([[float(rows[p,j][k]) for j in range(-7,8,2)] for p in PLANS])
           for k in ['source','gym',*MODELS]}
    lines = []
    witnesses = {}
    for target in ('source','gym'):
        y = arr[target]
        values = {}
        for k in MODELS:
            x = arr[k]
            e = absdiff(x,y)
            values[k] = dict(quadrant=(sectors(x)==sectors(y)).mean(axis=1),
                             rotation_mean=np.maximum(1-e/WIDTH,0).mean(axis=1),
                             tol15=(e<=np.pi/12).mean(axis=1),neg_mae_deg=-np.degrees(e).mean(axis=1))
        for a,b in itertools.combinations(MODELS,2):
            metrics = values[a].keys() if (a,b)==('geometric','structured') else ['quadrant']
            for metric in metrics:
                delta = values[a][metric]-values[b][metric]
                for tag,A in designs().items():
                    rhs = A.mean(axis=1)
                    low,x1,d1 = solve(A,rhs,delta)
                    neg_high,x2,d2 = solve(A,rhs,-delta)
                    assert low<=delta.mean()+1e-8 and -neg_high>=delta.mean()-1e-8
                    idx = 'row'+str(len(lines))
                    lines.append(dict(id=idx,target=target,left=a,right=b,metric=metric,preserve=tag,
                                      mean=delta.mean(),min_gap=low,max_gap=-neg_high))
                    witnesses[idx+'_x'] = np.stack((x1,x2))
                    witnesses[idx+'_d'] = np.stack((d1,d2))
    directory.mkdir(exist_ok=True,parents=True)
    save(directory/'laws.csv',lines)
    np.savez_compressed(directory/'witnesses.npz',**witnesses)


if __name__=='__main__':
    start = time.process_time()
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=ROOT/'endpoints.csv')
    parser.add_argument('--out',type=Path,default=ROOT)
    args = parser.parse_args()
    main(args.input,args.out)
    print('LP CPU seconds',time.process_time()-start)
