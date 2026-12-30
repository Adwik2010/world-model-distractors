"""Construct balanced two-choice tests without increasing any original case's weight.

Input CSV cell,id,label[,score_a,score_b]. All items have unit original mass.
For scores depending on both choices use envelope() with a symmetric edge table.
Python standard library. Run python matchtest.py demo.csv
"""
from collections import Counter,defaultdict
from fractions import Fraction as F
from functools import lru_cache
import argparse,csv

def design(labels):
    """Return retained item mass and one directed design, independent of model scores.
    Sample a retained arrow uniformly then flip a fair coin for the actual query.
    """
    n=len(labels)
    if not n:return 0,[]
    sizes=Counter(labels)
    m=max(sizes.values())
    # Also keep each equal label in one interval when two labels stringify the same.
    order=[j for k in sorted(sizes,key=lambda x:(-sizes[x],str(x))) for j in range(n) if labels[j]==k]
    shift=n//2
    arrows=[(i,j) for i,j in zip(order,order[shift:]+order[:shift]) if labels[i]!=labels[j]]
    if len(arrows)!=min(n,2*(n-m)):raise ArithmeticError('wrong yield')
    return len(arrows),arrows

def envelope(labels,scores):
    """Exact sum extrema for every objective, conditional on maximal total mass.
    scores[(i,j)] with i<j is a fixed-width vector of pair means for each unequal pair.
    Exponential in cell size. For large cells use assignment or matching instead.
    """
    n=len(labels)
    if n>16:raise ValueError('small-cell DP supports at most 16 items per cell')
    if not scores:
        if len(set(labels))>1:raise ValueError('missing edge scores')
        return 0,[],[]
    d=len(next(iter(scores.values())))
    allowed={(i,j) for i in range(n) for j in range(i+1,n) if labels[i]!=labels[j]}
    if set(scores)!=allowed or not d or any(len(v)!=d for v in scores.values()):raise ValueError('edge table')
    z=(0,)*d
    @lru_cache(None)
    def solve(mask):
        i=mask.bit_count()
        if i==n:return 0,z,z
        best=-1
        for j in range(n):
            if mask>>j&1 or (i!=j and labels[i]==labels[j]):continue
            k,a,b=solve(mask|(1<<j))
            if k<0:continue
            k+=int(i!=j)
            if k<best:continue
            v=z if i==j else scores[min(i,j),max(i,j)]
            lo=tuple(x+y for x,y in zip(a,v))
            hi=tuple(x+y for x,y in zip(b,v))
            if k>best:best,L,H=k,lo,hi
            else:L,H=tuple(map(min,L,lo)),tuple(map(max,H,hi))
        if best<0:return -1,z,z
        return best,L,H
    result=solve(0)
    solve.cache_clear()
    if result[0]!=design(labels)[0]:raise ArithmeticError('inconsistent DP')
    return result
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel');p.add_argument('--arrows',help='new design CSV')
    opts=p.parse_args()
    g=defaultdict(dict)
    with open(opts.panel,newline='',encoding='utf-8-sig') as f:
        rows=csv.DictReader(f)
        fields=set(rows.fieldnames or [])
        if not {'cell','id','label'}<=fields or len(fields&{'score_a','score_b'})==1:raise ValueError('schema')
        for r in rows:
            if not all(r[k] for k in ('cell','id','label')) or r['id'] in g[r['cell']]:raise ValueError('key')
            g[r['cell']][r['id']]=r
    arrows=[];mass=oracle=0;L=H=F()
    for c,items in g.items():
        order=sorted(items)
        y=[items[i]['label'] for i in order]
        retained,pairs=design(y)
        mass+=len(y);oracle+=max(Counter(y).values())
        arrows.extend((c,order[i],order[j]) for i,j in pairs)
        if 'score_a' in fields and retained:
            delta=[F(items[i]['score_a'])-F(items[i]['score_b']) for i in order]
            v={(i,j):((delta[i]+delta[j])/2,) for i in range(len(y)) for j in range(i+1,len(y)) if y[i]!=y[j]}
            m,lo,hi=envelope(y,v)
            L+=lo[0];H+=hi[0]
    if not mass:raise ValueError('empty panel')
    print('items',mass,'view ceiling',F(oracle,mass),'max balanced coverage',F(len(arrows),mass))
    if arrows and 'score_a' in fields:print('A minus B at max coverage',L/len(arrows),H/len(arrows))
    if opts.arrows:
        with open(opts.arrows,'x',newline='') as out:
            w=csv.writer(out);w.writerow(['cell','first','second']);w.writerows(arrows)
if __name__=='__main__':main()
