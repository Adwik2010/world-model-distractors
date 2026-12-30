"""Closed-form sensitivity under joint prefix, count, timing sum and slot matching."""
import csv,math,sys,itertools,json
from collections import defaultdict,Counter
from fractions import Fraction as F
from pathlib import Path

def strata(plans):
    cells=defaultdict(list)
    for p in plans:
        cells[(p[:-5],p.count('1'),sum(i for i,b in enumerate(p) if b=='1'))].append(p)
    pairs=defaultdict(list)
    for items in cells.values():
        assert len(items)<=2
        if len(items)==2:
            a,b=sorted(items,reverse=True)
            key=tuple(int(u)-int(v) for u,v in zip(a[-5:],b[-5:]))
            pairs[key].append((a,b))
    return cells,pairs

def interval(g,rho=F(1)):
    if not 0<=rho<=1:raise ValueError('density radius')
    C,pairs=strata(g)
    assert set(pairs).issubset({(1,-1,-1,1,0),(1,-1,0,-1,1),(0,1,-1,-1,1)})
    n=len(g)
    mean=sum(g.values())/n
    curve=[]
    median=0
    for cls,items in pairs.items():
        v=sorted([(g[a]-g[b],a,b) for a,b in items])
        mid=v[len(v)//2][0]
        median+=sum(abs(x[0]-mid) for x in v)
        for k in range(len(v)//2):
            high,low=v[-1-k],v[k]
            curve.append((high[0]-low[0],high[1:],low[1:]))
    curve.sort(reverse=True)
    delta=sum(v[0] for v in curve)-median
    assert delta==0 if isinstance(delta,F) else abs(delta)<1e-10
    low,high=mean-rho*median/n,mean+rho*median/n
    # Every listed adjustment is applied simultaneously at extremum.
    for sign,val in ((1,high),(-1,low)):
        q={p:F(1,n) for p in g}
        for _,(a,b),(c,d) in curve:
            q[a]+=sign*rho/n;q[b]-=sign*rho/n
            q[c]-=sign*rho/n;q[d]+=sign*rho/n
        assert min(q.values())>=(1-rho)/n and sum(q.values())==1
        assert all(sum(q[x] for x in r)==F(len(r),n) for r in C.values())
        assert all(sum(q[x] for x in g if x[i]=='1')==F(sum(x[i]=='1' for x in g),n) for i in range(len(next(iter(g)))))
        assert abs(sum(q[x]*g[x] for x in g)-val)<1e-10
    return low,high,curve

def run(out):
    root=Path(__file__).resolve().parent
    with (root/'continuous'/'endpoints.csv').open() as f:
        data=[r for r in csv.DictReader(f) if r['hold']=='4' and len(r['plan'])==10]
    with (root/'continuous'/'laws.csv').open() as f:table=[r for r in csv.DictReader(f) if r['preserve']=='joint']
    result=[]
    for r in table:
        def score(a,y):
            d=abs((a-y+math.pi)%(2*math.pi)-math.pi)
            quadrant=lambda x:math.floor((x%(2*math.pi))/(math.pi/2))
            return dict(quadrant=F(quadrant(a)==quadrant(y)),tol15=F(d<=math.pi/12),
                        rotation_mean=max(0,1-d/(math.pi/2)),neg_mae_deg=-math.degrees(d))[r['metric']]
        g=defaultdict(F)
        for row in data:
            l,h,y=[float(row[r[k]]) for k in ['left','right','target']]
            g[row['plan']]+=(score(l,y)-score(h,y))/8
        assert len(g)==252
        cells,pairs=strata(g)
        assert Counter(map(len,cells.values()))=={1:132,2:60} and sorted(map(len,pairs.values()))==[20]*3
        lo,hi,chain=interval(g)
        assert abs(lo-float(r['min_gap']))<1e-9 and abs(hi-float(r['max_gap']))<1e-9
        L,H,_=interval(g,F(1,3))
        result.append(dict(id=r['id'],target=r['target'],left=r['left'],right=r['right'],metric=r['metric'],
                           low=lo,high=hi,ratio2low=L,ratio2high=H))
    print('Verified analytic extrema against',len(result),'LP rows')
    with (out/'moments.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=result[0],lineterminator='\n')
        w.writeheader();w.writerows(result)
if __name__=='__main__':run(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
