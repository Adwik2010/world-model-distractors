"""Exact minimum restricted accuracy at all common masses. See FRONTIER.md.
CSV scene,id,image,group,target,bit,view. Each image in a scene must determine
group, target and bit. M compares same group and different targets. X crosses bit.
"""
import argparse,csv,sys
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
if __package__:
    from .fixed_switch import assignment
else:
    from fixed_switch import assignment

def edges(rows):
    fixed={};ids=set()
    if not rows:raise ValueError('empty scene')
    for r in rows:
        if any(not r[k].strip() for k in ('id','image','group','target','bit','view','scene')):raise ValueError('missing entry')
        if r['id'] in ids or r['bit'] not in ('0','1'):raise ValueError('id or bit')
        ids.add(r['id'])
        image=r['image'];z=(r['group'],r['target'],r['bit'])
        if fixed.setdefault(image,z)!=z:raise ValueError('image fails to determine matching attributes')
    n=len(rows)
    # Each internal arc in M contributes one query unit and possibly one matched unit.
    # X arcs have zero objective. Slack arcs between twins carry unused capacity.
    A=[{(i+n)%(2*n):(0,0)} for i in range(2*n)]
    for i,j in combinations(range(n),2):
        a,b=rows[i],rows[j]
        if a['group']==b['group'] and a['target']!=b['target']:
            A[i][j]=A[j][i]=(1,int(a['view']==b['view']))
        if a['bit']!=b['bit']:
            A[n+i][n+j]=A[n+j][n+i]=(0,0)
    return A
def hull(rows):
    A=edges(rows)
    def best(u,v):
        q=assignment([{j:-u*k-v*s for j,(k,s) in r.items()} for r in A])
        return tuple(map(sum,zip(*(A[i][j] for i,j in q))))
    zero=(0,0)
    top=best(len(rows)+1,1)
    if top==zero:return [zero]
    def chain(x,y):
        a,b=x;c,d=y
        z=best(b-d,c-a)
        if (b-d)*(z[0]-a)+(c-a)*(z[1]-b)<=0:return [x,y]
        if not a<z[0]<c:raise ArithmeticError('oracle returned a non-interior point')
        return chain(x,z)[:-1]+chain(z,y)
    return chain(zero,top)
def curve(rows):
    blocks=defaultdict(list)
    for r in rows:blocks[r['scene']].append(r)
    if not blocks:raise ValueError('empty table')
    changes=defaultdict(int)
    for b in blocks.values():
        points=hull(b)
        for (a,c),(u,v) in zip(points,points[1:]):changes[F(v-c,u-a)]+=u-a
    k=0;s=F(0);points=[(k,s)]
    for v in sorted(changes,reverse=True):
        k+=changes[v];s+=changes[v]*v
        points.append((k,s))
    return points
def accuracy(points,mass):
    mass=F(mass)
    if not 0<mass<=points[-1][0]:raise ValueError('mass must be positive and attainable')
    for (a,b),(c,d) in zip(points,points[1:]):
        if mass<=c:return 1-(b+(mass-a)*F(d-b,c-a))/(2*mass)
    raise ArithmeticError('mass')
def emit(points):
    return [dict(mass=k,protected=str(s),min_ceiling=str(accuracy(points,k)) if k else 'undefined') for k,s in points]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('csv');p.add_argument('--mass')
    a=p.parse_args()
    with open(a.csv,encoding='utf-8-sig',newline='') as f:
        r=csv.DictReader(f)
        if r.fieldnames!='scene id image group target bit view'.split():raise ValueError('wrong schema')
        points=curve(r)
    if a.mass:print(accuracy(points,a.mass))
    else:
        w=csv.DictWriter(sys.stdout,['mass','protected','min_ceiling'],lineterminator='\n')
        w.writeheader();w.writerows(emit(points))
if __name__=='__main__':main()
