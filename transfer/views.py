"""Recompute paired summaries and information bounds. Does not rerun any neural models."""
from transport import *
import numpy as np
from itertools import combinations
def cap(y,view):
    c=defaultdict(Counter)
    for p,t in zip(PLANS,y):c[view(p)][t]+=1
    return sum(max(t.values()) for t in c.values())/10.
def agreement(y,z,view):
    # Expected accuracy under independent relabeling of plan indices within groups.
    g=defaultdict(list)
    for k,p in enumerate(PLANS):g[view(p)].append(k)
    return sum(sum(y[i]==z[j] for i in I for j in I)/len(I) for I in g.values())/10.
def stats(r):
    y,z=r['labels'],r['answers']
    d=dict(acc=sum(a==b for a,b in zip(y,z,strict=True))/10.)
    assert len(y)==len(z)==10 and int(r['hits'])==round(10*d['acc'])
    signs=r['dot_sign']
    pairs=list(combinations(range(10),2))
    assert len(signs)==45 and signs.count('+')==int(r['all_win'])
    assert all((s=='x')==(y[i]==y[j]) for s,(i,j) in zip(signs,pairs))
    assert max(Counter(y).values())==int(r['modal'])
    total=int(r['all_pairs'])
    assert total==45-signs.count('x')
    d.update(modal=int(r['modal'])/10.,uniform=agreement(y,y,lambda p:0),shuffled=agreement(y,z,lambda p:0),
             classes=len(set(y)))
    if r['arm']=='timing':
        moment=lambda s:sum(j for j,x in enumerate(s) if x=='1')
        for name,h in [('first',lambda p:p[0]),('last',lambda p:p[-1]),('last2',lambda p:p[-2:]),
                       ('last3',lambda p:p[-3:]),('moment',moment),('all',lambda p:p)]:
            d['cap_'+name]=cap(y,h)
            d['shuffle_'+name]=agreement(y,z,h)
        assert d['cap_all']==1
    for tag in ('all','moment'):
        for v in ('pairs','win','tie'):d[tag+'_'+v]=int(r[tag+'_'+v])
    d['win_incomplete']=sum(s=='+' and (y[i]!=z[i] or y[j]!=z[j]) for s,(i,j) in zip(signs,pairs))
    d['win_neither']=sum(s=='+' and y[i]!=z[i] and y[j]!=z[j] for s,(i,j) in zip(signs,pairs))
    same=[s for s,(i,j) in zip(signs,pairs) if s!='x' and PLANS[i][-1]==PLANS[j][-1]]
    if r['arm']=='timing':d.update(last_matched=len(same),last_wins=same.count('+'),last_ties=same.count('0'))
    return d
def compute(folder):
    allstats=[];contrasts=[]
    for split,n in [('pilot',24),('confirmation',128)]:
        rs=load(split)
        assert len(rs)==n*2*6*(2 if n==24 else 1)
        for arm in sorted(set(r['arm'] for r in rs)):
            rng=np.random.default_rng(20261229)
            ix=rng.integers(0,n,size=(5000,n))
            store={}
            for m in ('push','latent'):
                for mode in ('ordered','pooled','reverse','persist','last','unscaled'):
                    sel=sorted([r for r in rs if (r['arm'],r['model'],r['mode'])==(arm,m,mode)],key=lambda r:int(r['scene']))
                    assert [int(r['scene']) for r in sel]==list(range(n))
                    scores=list(map(stats,sel))
                    D={k:np.array([u[k] for u in scores]) for k in scores[0]}
                    store[m,mode]=D
                    allstats.append(dict(split=split,arm=arm,model=m,mode=mode,
                        **{k:round(float(v.sum() if v.dtype.kind in 'iu' else v.mean()),10) for k,v in D.items()}))
            def contrast(name,x,y):
                delta=x-y
                l,h=np.quantile(delta[ix].mean(1),[.025,.975])
                contrasts.append(dict(split=split,arm=arm,test=name,
                    gain=round(float(delta.mean()),10),low=round(float(l),10),high=round(float(h),10)))
            for m in ('push','latent'):
                v=store[m,'ordered']
                for z in ('pooled','reverse','persist','last','unscaled'):
                    contrast(m+'-'+z,v['acc'],store[m,z]['acc'])
                for z in v:
                    if z.startswith(('cap_', 'shuffl')) or z in ('modal','uniform'):
                        contrast(m+'-'+z,v['acc'],v[z])
            contrast('push-latent',store['push','ordered']['acc'],store['latent','ordered']['acc'])
    folder.mkdir(exist_ok=True,parents=True)
    for arm in ('timing','direction'):write(folder/(arm+'.csv'),[r for r in allstats if r['arm']==arm])
    write(folder/'paired.csv',contrasts)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'summaries')
    compute(p.parse_args().out)
