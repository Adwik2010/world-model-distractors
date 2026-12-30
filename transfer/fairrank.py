"""Sharp paired-score intervals for finite benchmarks. Standard-library certificate check.
Solve: python fairrank.py panel.csv proof.json [--match outcome|slots|both|none] [--box 1/2 2]
Verify: python fairrank.py panel.csv proof.json --verify
CSV fields scene,plan,label,a,b. One row per combination. Larger scores better.
Optional slots use fixed-width binary plan strings. No assumption about unlabeled cells.
"""
import argparse,csv,json
from fractions import Fraction as F
from pathlib import Path
from collections import defaultdict

def panel(rows):
    bank={}
    for r in rows:
        key=r['scene'],r['plan']
        if key in bank or not all(key) or not r['label']:raise ValueError('duplicate/empty identifier')
        bank[key]=r['label'],F(r['a']),F(r['b'])
    if not bank:raise ValueError('empty panel')
    n=len(set(x for x,y in bank));m=len(set(y for x,y in bank))
    if n*m!=len(bank):raise ValueError('incomplete crossing')
    keys=sorted(bank)
    return [(i,j,*bank[i,j]) for i,j in keys]

def groups(data,match):
    if match not in ('none','outcome','slots','both'):raise ValueError(match)
    by=defaultdict(list)
    for k,(i,p,t,a,b) in enumerate(data):
        by['scene',i].append(k)
        by['plan',p].append(k)
        if match in ('outcome','both'):by['outcome',i,t].append(k)
        if match in ('slots','both'):
            if len(p)!=len(data[0][1]) or set(p)-set('01'):raise ValueError('need binary plan')
            for j,x in enumerate(p):
                if x=='1':by['slot',i,j].append(k)
    return [by[key] for key in sorted(by)]

def shape(data,match,box):
    lo,hi=map(F,box)
    if not 0<=lo<=1<=hi:raise ValueError('box must include uniform')
    return groups(data,match),lo,hi

def require(condition):
    if not condition:raise ValueError('invalid certificate')

def check(data,proof):
    cells,l,h=shape(data,proof['match'],proof['box'])
    n=len(data)
    vals=[]
    for end,s in [('min',1),('max',-1)]:
        x=list(map(F,proof[end]['x']))
        y=list(map(F,proof[end]['y']))
        require(len(x)==n and len(y)==len(cells))
        require(min(x)>=l and max(x)<=h)
        c=[s*(a-b) for i,p,t,a,b in data]
        residual=c[:]
        lower=0
        for g,price in zip(cells,y):
            require(sum(x[k] for k in g)==len(g))
            lower+=len(g)*price
            for k in g:residual[k]-=price
        lower+=sum(min(r*l,r*h) for r in residual)
        actual=sum(p*q for p,q in zip(c,x))
        require(lower==actual)
        vals.append(s*actual/n)
    return tuple(vals)

def solve(data,match='none',box=None):
    from scipy.sparse import coo_matrix
    from scipy.optimize import linprog
    if box is None:box=(0,len({r[1] for r in data}))
    cells,l,h=shape(data,match,box)
    n=len(data)
    row,col=zip(*[(j,k) for j,g in enumerate(cells) for k in g])
    mat=coo_matrix(([1.]*len(row),(row,col)),shape=(len(cells),n)).tocsr()
    proof=dict(match=match,box=[str(l),str(h)])
    for end,s in [('min',1),('max',-1)]:
        c=[float(s*(a-b)) for i,p,t,a,b in data]
        res=linprog(c,A_eq=mat,b_eq=list(map(len,cells)),bounds=(float(l),float(h)),method='highs-ds')
        if not res.success:raise ArithmeticError(res.message)
        def rational(v):return [str(F(float(f)).limit_denominator(10**7)) for f in v]
        proof[end]=dict(x=rational(res.x),y=rational(res.eqlin.marginals))
    check(data,proof)
    return proof
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('panel',type=Path);p.add_argument('proof',type=Path)
    p.add_argument('--box',nargs=2)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--match',choices=('none','outcome','slots','both'))
    args=p.parse_args()
    with args.panel.open(encoding='utf-8-sig',newline='') as f:data=panel(csv.DictReader(f))
    if args.verify:
        proof=json.loads(args.proof.read_text())
        if args.match:require(proof['match']==args.match)
        if args.box:require(list(map(F,args.box))==list(map(F,proof['box'])))
    else:
        proof=solve(data,args.match or 'none',args.box)
        with args.proof.open('x') as out:json.dump(proof,out)
    lo,hi=check(data,proof)
    print('condition',proof['match'],'box',proof['box'],'uniform',sum(a-b for i,p,t,a,b in data)/len(data),
          'min',lo,'max',hi)
if __name__=='__main__':main()
