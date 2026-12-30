"""Minimum TV and minimum ratio of largest to smallest cell density for a tie.
All equalities and box checks use fractions. Re-solving also requires SciPy.
"""
from transport import read,write,ROOT
import argparse, json
from fractions import Fraction as F
from pathlib import Path
import fairrank as fr

def spec(data,match,mode):
    idx=fr.groups(data,match)
    n=len(data)
    gap=[a-b for i,p,t,a,b in data]
    m=len({p for i,p,t,a,b in data})
    rows=[]
    if mode=='tv':
        # x=1+u-v, x>=0. Paired positive excess is the TV cost.
        for G in idx:rows.append(([(j,1) for j in G]+[(j+n,-1) for j in G],0))
        rows.append((list(enumerate(gap))+list(enumerate([-v for v in gap],n)),-sum(gap)))
        return rows,[m-1]*n+[1]*n,[1]*n+[0]*n
    if mode!='ratio':raise ValueError(mode)
    # z=x/max(x), k=mean(z). Maximise r<=min(z) and z<=1.
    for G in idx:rows.append(([(j,1) for j in G]+[(n,-len(G))],0))
    rows.append((list(enumerate(gap)),0))
    for j in range(n):rows.append(([(j,1),(n+1,-1),(n+2+j,-1)],0))
    return rows,[1]*(2*n+2),[0]*(n+1)+[-1]+[0]*n

def exact(data,match,mode,proof):
    rows,h,c=spec(data,match,mode)
    w=list(map(F,proof['primal']));y=list(map(F,proof['dual']))
    assert len(w)==len(c) and len(y)==len(rows)
    assert all(0<=a<=b for a,b in zip(w,h))
    val=sum(a*b for a,b in zip(w,c))
    d=c.copy();lower=0
    for (row,b),q in zip(rows,y):
        assert sum(w[j]*a for j,a in row)==b
        lower+=q*b
        for j,a in row:d[j]-=q*a
    assert lower+sum(u*min(v,0) for u,v in zip(h,d))==val
    n=len(data)
    if mode=='ratio':
        if val==0:return 'infinite'
        x=[v/w[n] for v in w[:n]]
        assert max(x)/min(x)==-1/val
        result=-1/val
    else:
        x=[1+v-u for v,u in zip(w[:n],w[n:])]
        assert sum(abs(z-1) for z in x)==2*val
        result=val/n
    assert sum(x)==n and min(x)>=0
    assert all(sum(x[j] for j in G)==len(G) for G in fr.groups(data,match))
    assert sum(z*(r[-2]-r[-1]) for z,r in zip(x,data))==0
    return str(result)
def opt(data,match,mode):
    from scipy.optimize import linprog
    from scipy.sparse import coo_matrix
    rows,h,c=spec(data,match,mode)
    i,j,t=zip(*[(k,j,float(z)) for k,(r,b) in enumerate(rows) for j,z in r if z])
    A=coo_matrix((t,(i,j)),shape=(len(rows),len(h))).tocsr()
    ans=linprog(c,A_eq=A,b_eq=[float(b) for r,b in rows],bounds=[(0,v) for v in h],method='highs-ds')
    if not ans.success:raise ArithmeticError(ans.message)
    def rat(v):return [str(F(float(a)).limit_denominator(10**6)) for a in v]
    return dict(primal=rat(ans.x),dual=rat(ans.eqlin.marginals))
def run(folder,verify):
    results=[]
    for split in ('pilot','confirmation'):
        data=fr.panel(read(folder/(split+'.csv')))
        for match in ('none','slots','outcome','both'):
            f=folder/(split+'_'+match+'_free.json')
            p=json.loads(f.read_text())
            assert p['match']==match and p['box']==['0','10']
            a,b=fr.check(data,p)
            row=dict(split=split,match=match)
            for mode in ('tv','ratio'):
                if not a<=0<=b:
                    row[mode]='impossible'
                    continue
                f=folder/(split+'_'+match+'_'+mode+'.json')
                if verify:proof=json.loads(f.read_text())
                else:
                    proof=opt(data,match,mode)
                    f.write_text(json.dumps(proof,separators=(',',':')))
                row[mode]=exact(data,match,mode,proof)
            print(row,flush=True);results.append(row)
    if verify:assert read(folder/'tie.csv')==results
    else:write(folder/'tie.csv',results)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'couplings')
    p.add_argument('--verify',action='store_true')
    opts=p.parse_args();run(opts.out,opts.verify)
