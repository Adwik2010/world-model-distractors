"""Numerical spot checks for text, supplement, and counterexamples, from saved records."""
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path
from itertools import combinations
import csv
import math
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
T=HERE/'transfer'
sys.path.insert(0,str(T))
from utility import fixed_switch as fs

def rows(p):
    with (T/p).open(newline="") as f:
        return list(csv.DictReader(f))

def physical():
    for name, sf, count, limits in [
        ('visual','ablation/results/scenes.csv',860,(13,373,718,992)),
        ('replication','replication/scenes.csv',916,(7,383,734,977))]:
        panel=fs.pusht(T/sf,T/('ordered_d.npz' if name=='visual' else name+'/ordered_d.npz'))
        pairs={(int(r['scene']),int(r['j']),int(r['k'])):r for r in rows(name+'/separations.csv')}
        m,x=([pairs[s,i,j] for s,edges in panel.items() for t,i,j in edges if t==test]
             for test in ('M','X'))
        assert (len(m),len(x))==(count,3072)
        assert tuple(fn(int(r['pixels']) for r in group) for group in [m,x] for fn in [min,max])==limits
        assert max(float(r['T']) for r in m)<.883 and min(float(r['T']) for r in x)>3.970

def controls():
    p=defaultdict(dict)
    for r in rows('third/pairs.csv'):
        p[r['scene']][r['test'],int(r['i']),int(r['j'])]=(F(r['centroid']),F(r['B']))
    stats={r['metric']:(r['low'],r['high']) for r in fs.summarize(p)}
    print('Pilot projection minus B on panel 3',stats['within_gap'],stats['cross_gap'])
    for mode in ['A','B']:
        a=[r for r in rows('third/results.csv') if r['rule']==mode+'_perm' and 'gap' in r['metric']]
        for row in a:
            lo,hi=-F(row['high']),-F(row['low'])
            print(mode,'actual minus permutation',row['metric'],lo,hi)
            assert lo<0<hi
    rad=np.linalg.norm(np.load(T/'third/features.npy')[:,:,1:3],axis=2)
    g=defaultdict(list)
    for s,edges in p.items():
        for test,i,j in edges:
            g[test].append(abs(rad[int(s),i]-rad[int(s),j]))
    assert round(max(g['M']),3)==1.132 and round(min(g['X']),3)==.938

def pendulum():
    panel=defaultdict(list)
    for r in rows('continuous/endpoints.csv'):
        plan=r['plan']
        if r['hold']=='4' and len(plan)==10:
            panel[r['ninths'],plan[:5],sum(i for i,x in enumerate(plan) if x=='1')].append(r)
    def label(r,k):
        return int(float(r[k])%math.tau/(math.pi/2))
    q=[r for cell in panel.values() if len({label(r,'gym') for r in cell})>1 for r in cell]
    assert len(q)==488 and max(map(len,panel.values()))==2
    assert [sum(label(r,'gym')==label(r,k) for r in q)
            for k in ['naive','geometric','unstructured','structured']]==[113,260,212,295]
    r=rows('pendulum/scores.csv')[0]
    assert [int(r[k]) for k in ['mass','now_plan','history_joint','history_plan']]==[2016,1040,1772,2016]

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError("Assertions must remain enabled")
    physical()
    controls()
    pendulum()
    print("Supplement checks passed.")
