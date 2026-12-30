"""How much can a gain vary if two maximum designs also retain identical queries?

The generic exposure switch fixes item weights within each design. Here a second
copy is linked to the first by equal M incidences. The objective is the difference
of their X-minus-M gains, maximizing over shared incidences too. A separate LP
per item checks whether it can have positive weight in some maximum design.
"""
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path
import csv
import sys
from direct import solve, dot
from utility import fixed_switch as fs

ROOT=Path(__file__).resolve().parent

def best(size, c, caps, constraints):
    x,denom=solve(size,{i:-v for i,v in c.items()},caps,constraints)
    return Q(dot(c,x),denom)

def sensitivity(edges):
    k,ranges=fs.solve(edges)
    if not k:
        return Counter()
    size=len(edges)
    items=sorted({i for t,a,b in edges for i in [a,b]})
    degree=[{p:1 for p,(t,a,b) in enumerate(edges) if t=='M' and i in (a,b)}
            for i in items]
    caps=[(d,1) for d in degree]
    constraints=[({p:1 if t=='M' else -1 for p,(t,a,b) in enumerate(edges)
                   if i in (a,b)},0) for i in items]
    constraints.append(({p:2 for p,(t,_,_) in enumerate(edges) if t=='M'},k))

    def copy(row,sign=1):
        return {i+size:sign*v for i,v in row.items()}
    coupled=constraints+[(copy(r),v) for r,v in constraints]+[(d|copy(d,-1),0) for d in degree]
    result=Counter(mass=k,possible=sum(bool(d) and best(size,d,caps,constraints)>0 for d in degree))
    for model,label in enumerate('AB'):
        # Scores are means over orientations. Restore the two decisions.
        cost={p:(2 if t=='X' else -2)*edges[t,a,b][model]
              for p,(t,a,b) in enumerate(edges)}
        assert all(v.denominator==1 for v in cost.values())
        cost={p:int(v) for p,v in cost.items()}
        width=best(2*size,cost|copy(cost,-1),caps,coupled)
        full=ranges[label+'_gain','high']-ranges[label+'_gain','low']
        assert 0<=width<=full
        result[label+'_free']=full
        result[label+'_fixed']=width
    return result

def audit():
    rows=[]
    for panel,(sf,ds) in enumerate([
            ('ablation/results/scenes.csv','ordered_d.npz'),
            ('replication/scenes.csv','replication/ordered_d.npz'),
            ('third/scenes.csv','third/ordered_d.npz')],1):
        totals=Counter()
        for edges in fs.pusht(ROOT/sf,ROOT/ds).values():
            totals.update(sensitivity(edges))
        row=dict(panel=panel,mass=totals['mass'],possible=totals['possible'])
        for label in ['A_free','A_fixed','B_free','B_fixed']:
            row[label]=str(Q(totals[label],totals['mass']))
        rows.append(row)
        print(row,flush=True)
    return rows

if __name__=='__main__':
    if not __debug__:
        raise RuntimeError('Assertions required')
    results=audit()
    path=ROOT/'exposure.csv'
    if sys.argv[1:]==['--write']:
        with path.open('w',newline='') as f:
            w=csv.DictWriter(f,results[0].keys(),lineterminator='\n')
            w.writeheader()
            w.writerows(results)
    else:
        with path.open(newline='') as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in results]
