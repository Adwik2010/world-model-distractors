"""Secondary checks of fixed prediction distances. No tuning or changes to the locked test."""
from transport import *
import math
import numpy as np
from matchtest import design,envelope
from collections import Counter, defaultdict

def shortcut(y):
    c=Counter(y);counts=sorted(c.values(),reverse=True)
    last={t:p[-1] for p,t in zip(PLANS,y)}
    assert all(last[t]==p[-1] for p,t in zip(PLANS,y))
    pairs=[(i,j) for i,j in itertools.permutations(c,2) if [c[i],c[j]]==counts[:2]]
    hits=[c[i]*(last[i]=='0')+c[j]*(last[j]=='1') for i,j in pairs]
    return min(hits),F(sum(hits),len(hits)),max(hits)

def cell(keys,labels,scores):
    blocks=defaultdict(list)
    for i,k in enumerate(keys):blocks[k].append(i)
    for group in blocks.values():
        get=lambda i,j:scores[group[i],group[j]]
        y=[labels[k] for k in group]
        n,arrows=design(y)
        edges={(i,j):get(i,j) for i,j in itertools.combinations(range(len(y)),2) if y[i]!=y[j]}
        oracle=max(Counter(y).values())
        if not n:
            yield oracle,0,None,None,None
            continue
        m,lo,hi=envelope(y,edges)
        assert n==m
        mid=tuple(sum(col) for col in zip(*(edges[min(i,j),max(i,j)] for i,j in arrows)))
        yield oracle,m,lo,mid,hi
def collect(view,items,fields,unit):
    cap=mass=0
    L=[0]*len(fields);A=L.copy();H=L.copy()
    for oracle,k,l,m,h in items:
        cap+=oracle;mass+=k
        if k:
            for out,z in zip((L,A,H),(l,m,h)):
                for i,v in enumerate(z):out[i]+=v
    return [dict(view=view,original_oracle=cap,retained=mass,metric=name,low=F(a,unit*mass),
             canonical=F(b,unit*mass),high=F(c,unit*mass)) for name,a,b,c in zip(fields,L,A,H)]
def push(out):
    cases=read(ROOT/'ablation'/'results'/'scenes.csv')
    source={(int(r['scene']),r['model']):r for r in load('confirmation') if r['mode']=='ordered'}
    distances=dict(np.load(ROOT/'ordered_d.npz',allow_pickle=False))
    panels=defaultdict(list);checks=[];edges=[]
    fields=['single_A','single_B','single_gap','assignment_A','assignment_B','assignment_gap']
    margins=[]
    for i,r in enumerate(cases):
        assert i==int(r['scene'])
        y=r['rgb_labels'];t=r['T_labels'];u=r['agent_labels']
        z=shortcut(y)
        record=dict(scene=i,low=z[0],expected=z[1],high=z[2])
        a={}
        for m,dall in distances.items():
            raw=source[i,m]
            d=dall[i]
            assert raw['labels']==y and np.isfinite(d).all() and d.shape==(10,10)
            assert ''.join(y[k] for k in d.argmin(1))==raw['answers']
            possible={v for v,k in zip(y,raw['answers']) if k==v}
            record[m+'_upper']=sum(v in possible for v in y)
            distinct=list(map(int,sorted(set(y))))
            gaps=np.diff(np.sort(d[:,distinct],axis=1),axis=1)[:,0]
            margins.extend(gaps.tolist())
            assert min(gaps)>0
            a[m]={}
            for sign,(j,k) in zip(raw['dot_sign'],itertools.combinations(range(10),2)):
                if y[j]==y[k]:
                    assert t[j]==t[k] and sign=='x'
                    continue
                # Two separate nearest-neighbour decisions and an optional paired assignment.
                v,w=d[j,k]-d[j,j],d[k,j]-d[k,k]
                assert v!=0 and w!=0
                assert ('+' if v+w>2e-10/192 else '-' if v+w< -2e-10/192 else '0')==sign
                a[m][j,k]=(int(v>0)+int(w>0),{'+':2,'-':0,'0':1}[sign])
        checks.append(record); scores={}
        for (j,k),(v,w) in a['push'].items():
            b,c=a['latent'][j,k]
            scores[j,k]=(v,b,v-b,w,c,w-c)
            if u[j]==u[k] and t[j]!=t[k]:
                assert PLANS[j][-1]==PLANS[k][-1]
                edges.append(dict(scene=i,left=PLANS[j],right=PLANS[k],A=v,B=b,assignment_A=w,assignment_B=c))
        for name,key,label in [('RGB',10*'0',y),('RGB_last',[p[-1] for p in PLANS],y),
                               ('T_agent',u,t),('T_last',[p[-1] for p in PLANS],t)]:
            panels[name].extend(cell(key,label,scores))
    print('shortcut',*[sum(q[k] for q in checks) for k in list(checks[0])[1:]],'min MSE margin',min(margins))
    print('T pairs',len(edges),[sum(v[k] for v in edges) for k in list(edges[0])[3:]])
    write(out/'counts.csv',checks);write(out/'matched.csv',edges)
    return sum([collect(k,v,fields,2) for k,v in panels.items()],[])
def pend(out):
    bank=read(ROOT/'continuous'/'endpoints.csv')
    keys=['naive','geometric','unstructured','structured']
    allrows=[]
    for ref in ['source','gym']:
        for what in ['summary','position']:
            g=defaultdict(list);table=[]
            for r in bank:
                p=r['plan']
                if r['hold']!='4' or len(p)!=10:continue
                key=(r['ninths'],p[:5],sum(i for i,v in enumerate(p) if v=='1')) if what=='summary' else (p,)
                q=lambda k:math.floor((float(r[k])%math.tau)/(math.pi/2))
                hits=[int(q(m)==q(ref)) for m in keys]
                g[key].append((q(ref),hits+[hits[1]-hits[3]]))
                table.append(dict(cell='_'.join(map(str,key)),id=p+'_'+r['ninths'],label=q(ref),score_a=hits[1],score_b=hits[3]))
            rows=[]
            for group in g.values():
                y=[r[0] for r in group]
                scores={(i,j):tuple(a+b for a,b in zip(x[1],z[1]))
                     for i,x in enumerate(group) for j,z in enumerate(group) if i<j and x[0]!=z[0]}
                rows.extend(cell([0]*len(y),y,scores))
            allrows+=collect(ref+'_'+what,rows,keys+['gap'],2)
            if ref=='gym' and what=='summary':write(out/'gym.csv',table)
    return allrows
def run(out):
    out.mkdir(parents=True,exist_ok=True)
    rows=push(out)+pend(out)
    write(out/'pairing.csv',rows)
    for r in rows:print(*list(r.values())[:4],*[round(100*float(v),2) for v in list(r.values())[4:]])
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'balanced')
    run(p.parse_args().out)
