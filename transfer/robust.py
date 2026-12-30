"""Finite sensitivity to fitting the single-coordinate rule on 23 of 24 pilot scenes.
Also check the first panel's opposite-bit versus matched visual separation.
"""
from transport import *
from matchtest import design,envelope
from visualprobe import extract
from collections import defaultdict,Counter
from itertools import combinations
import numpy as np
def signs():
    with np.load(ROOT/'arena'/'scenes.npz') as z:
        Y=np.array([extract(x[0],a[0],t[0])[:,1] for x,a,t in zip(z['context'],z['commands'],z['target'])])
    gap=np.stack([Y[:,j]-Y[:,[k for k,q in enumerate(PLANS) if q[-1]==p[-1] and k!=j]].mean(1)
                   for j,p in enumerate(PLANS)],axis=1)
    sign=lambda x:''.join('+' if s>0 else '-' if s<0 else '0' for s in x)
    return sign(gap.mean(0)),Counter(sign(np.delete(gap,i,axis=0).mean(0)) for i in range(24))
def run(out):
    gold,sensitivity=signs();print('original',gold,'leave one out',sensitivity)
    results=[]
    for stage,data in [('first','visual'),('second','replication')]:
        rows=read(ROOT/('ablation/results/scenes.csv' if data=='visual' else 'replication/scenes.csv'))
        feat=np.load(ROOT/data/'features.npy')[:,:,1]
        D=dict(np.load(ROOT/('ordered_d.npz' if data=='visual' else 'replication/ordered_d.npz')))
        for pattern in sorted(set(sensitivity)|{gold}):
            sgn=[{'-':-1,'+':1,'0':0}[z] for z in pattern]
            zlo=np.zeros(3,int);zhi=zlo.copy();mass=0
            for i,row in enumerate(rows):
                g=defaultdict(list);t=row['T_labels']
                for p,k in enumerate(row['agent_labels']):g[k].append(p)
                for G in g.values():
                    y=[t[j] for j in G]
                    if len(set(y))==1:continue
                    w={}
                    for j,k in combinations(range(len(G)),2):
                        if y[j]==y[k]:continue
                        a,b=G[j],G[k]
                        def choose(u,v):
                            delta=sgn[u]*(feat[i,u]-feat[i,v])
                            return 1 if delta==0 else 2*int(delta>0)
                        f=choose(a,b)+choose(b,a)
                        def win(d,u,v):
                            return 1 if d[i,u,u]==d[i,u,v] else 2*int(d[i,u,u]<d[i,u,v])
                        w[j,k]=(f,)+tuple(f-win(D[m],a,b)-win(D[m],b,a) for m in ('push','latent'))
                    n,lo,hi=envelope(y,w);mass+=n;zlo+=lo;zhi+=hi
            row=dict(panel=stage,sign=pattern,original=int(pattern==gold),deletions=sensitivity[pattern],mass=mass)
            for j,name in enumerate(['score','minus_A','minus_B']):
                for key,v in zip(['low','high'],[zlo,zhi]):row[name+'_'+key]=str(F(int(v[j]),4*mass))
            results.append(row)
            print(row)
    write(out/'deletion.csv',results)

def dependency():
    from moments import strata
    from math import tau
    bank=read(ROOT/'continuous'/'endpoints.csv')
    scores=defaultdict(dict)
    for row in bank:
        if row['hold']!='4' or len(row['plan'])!=10:continue
        q=lambda k:int((float(row[k])%tau)//(tau/4))
        scores[row['plan']][row['ninths']]=int(q('geometric')==q('gym'))-int(q('structured')==q('gym'))
    cells,_=strata(scores);base=counter=0
    for g in cells.values():
        base+=sum(sum(scores[p].values()) for p in g)
        if len(g)==1:counter+=sum(scores[g[0]].values());continue
        a,b=map(scores.get,g)
        v=sorted(a,key=lambda j:a[j]-b[j])
        counter+=2*(sum(a[j] for j in v[4:])+sum(b[j] for j in v[:4]))
        for k in (6,8):assert g[0][k]!=g[1][k]
    assert (base,counter)==(-71,48)
    print('Gymnasium velocity coupling',base,counter)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'visual')
    dependency();run(p.parse_args().out)
