"""Change the competitor with exactly the same query and candidate marginals.
Optimize over all pairs of finite designs at maximum common mass. Check rational duality.
"""
import numpy as np,itertools,json,sys,argparse
from pathlib import Path
from fractions import Fraction as F
from matchtest import design
from transport import PLANS,ROOT,read,write
from collections import Counter,defaultdict
B=[int(p[-1]) for p in PLANS]
METRICS=['A_within','B_within','A_cross','B_cross','A_gain','B_gain','within_gap','cross_gap','gap_change','centroid_within','centroid_cross','centroid_minus_A_within','centroid_minus_B_within','centroid_minus_A_cross','centroid_minus_B_cross','last_cross_A','last_cross_B','last_cross_gap']

def system(r,D,x,sgn):
    T,U=r['T_labels'],r['agent_labels']
    parts=defaultdict(list)
    for i,v in enumerate(U):parts[v].append(i)
    m=[0,0]
    for g in parts.values():
        assert len(set(B[i] for i in g))==1
        m[B[g[0]]]+=design([T[i] for i in g])[0]
    mass=2*min(m)
    if mass==0:return None
    J=[];C=[]
    for i,j in itertools.combinations(range(10),2):
        cross=B[i]!=B[j]
        if not cross and (U[i]!=U[j] or T[i]==T[j]):continue
        assert T[i]!=T[j] and (U[i]!=U[j])==cross
        s=[]
        for d in D:
            assert d[i,i]!=d[i,j] and d[j,j]!=d[j,i]
            s.append(int(d[i,i]<d[i,j])+int(d[j,j]<d[j,i]))
        a,b=s;v=1 if cross else -1
        C.append([a*(not cross),b*(not cross),a*cross,b*cross,v*a,v*b,(a-b)*(not cross),
                  (a-b)*cross,v*(a-b)])
        cp=sum(1 if sgn[u]*(x[u]-x[vv])>0 else 0 if x[u]!=x[vv] else F(1,2) for u,vv in ((i,j),(j,i)))
        A0=[]
        for d in D:
            tmp=F()
            for u,vv in ((i,j),(j,i)):
                group=[k for k in range(10) if B[k]==B[u]]
                assert all(d[k,u]!=d[k,vv] for k in group)
                tmp+=F(sum(int(d[k,u]<d[k,vv]) for k in group),len(group))
            A0.append(tmp)
        f,g=A0
        C[-1].extend([cp*(not cross),cp*cross,(cp-a)*(not cross),(cp-b)*(not cross),
                      (cp-a)*cross,(cp-b)*cross,f*cross,g*cross,(f-g)*cross])
        J.append((i,j,cross))
    incidence=[[int(k in (i,j) and not c) for i,j,c in J] for k in range(10)]
    same=[[int(k in (i,j))*(1 if c else -1) for i,j,c in J] for k in range(10)]
    A=incidence+same+[[2*int(not c) for i,j,c in J]]
    return mass,A,[1]*10+[0]*10+[mass],list(zip(*C))
def solve(A,b,c):
    from scipy.optimize import linprog
    res=linprog(list(map(float,c)),A_ub=A[:10],b_ub=b[:10],A_eq=A[10:],b_eq=b[10:],method='highs-ds')
    assert res.success
    vec=list(res.x)+list(res.ineqlin.marginals)+list(res.eqlin.marginals)
    return [str(F(float(v)).limit_denominator(10000)) for v in vec]
def verify(A,b,c,code):
    n=len(c)
    x=list(map(F,code[:n]));y=list(map(F,code[n:]))
    assert len(x)==n and len(y)==len(b) and min(x)>=0 and max(y[:10])<=0
    for k,row in enumerate(A):
        use=sum(x[j]*a for j,a in enumerate(row) if a)
        assert (use<=b[k] if k<10 else use==b[k])
    for j,col in enumerate(zip(*A)):
        assert sum(y[k]*a for k,a in enumerate(col) if a)<=c[j]
    primal=sum(q*a for q,a in zip(x,c))
    assert primal==sum(q*a for q,a in zip(y,b))
    return primal
def run(folder,check,scene_file=ROOT/'ablation'/'results'/'scenes.csv',distance_file=ROOT/'ordered_d.npz'):
    proof=folder/'switch.json'
    records=json.loads(proof.read_text()) if check else {}
    dist=dict(np.load(distance_file))
    from visualprobe import pilot
    sgn=np.sign(pilot()[:,1]).astype(int).tolist()
    assert all(sgn)
    features=np.load(folder/'features.npy',allow_pickle=False)
    count=0;total=0
    stats=Counter();queries=[]
    for i,r in enumerate(read(scene_file)):
        assert int(r['scene'])==i
        sy=system(r,[dist[m][i] for m in ['push','latent']],features[i,:,1],sgn)
        if not sy:continue
        mass,A,b,C=sy
        count+=1;total+=mass
        queries.append(dict(scene=i,mass=mass))
        for name,coeff in zip(METRICS,C):
            for sign in (1,-1):
                key=str(i)+'_'+name+'_'+str(sign)
                c=[sign*v for v in coeff]
                if not check:records[key]=solve(A,b,c)
                val=sign*verify(A,b,c,records[key])
                stats[name,sign]+=val
    assert len(records)==count*len(METRICS)*2
    table=[dict(metric=name,scenes=count,mass=total,low=str(stats[name,1]/total),high=str(stats[name,-1]/total)) for name in METRICS]
    print('common mass',total,'scenes',count)
    for r in table:print(r['metric'],r['low'],r['high'],*[round(100*float(F(r[k])),4) for k in ['low','high']])
    if check:
        assert table==[{k:(int(v) if k in ('mass','scenes') else v) for k,v in q.items()} for q in read(folder/'switch.csv')]
    else:
        proof.write_text(json.dumps(records,separators=(',',':')))
        write(folder/'switch.csv',table);write(folder/'switch_scenes.csv',queries)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--verify',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'visual')
    opts=p.parse_args();run(opts.out,opts.verify)
