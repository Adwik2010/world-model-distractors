"""Post hoc positive controls. No training outside the pilot."""
from transport import *
import numpy as np,hashlib
from matchtest import design,envelope
from balance import collect,cell
from itertools import combinations
def grey(x):
    mask=(x==[119,136,153]).all(-1)|(x==[143,163,184]).all(-1)
    return np.array(np.where(mask)[::-1]).T.astype(float)
def extract(x,plan,targets):
    f=plan[0].sum(0);f/=np.linalg.norm(f)
    assert np.max(np.abs(plan.sum(1)-f))<1e-10
    side=np.array([f[1],-f[0]])
    origin=np.array(np.where(x[:,:,2].astype(int)-x[:,:,0]>100)[::-1]).mean(1)
    if (grey(x).mean(0)-origin)@side<0:side=-side
    def features(image):
        xy=grey(image)-origin
        u,v=xy@f,xy@side
        return [len(xy),u.mean(),v.mean(),(u*u).mean(),(v*v).mean(),(u*v).mean()]
    return np.array([features(a) for a in targets])
def measure(folder):
    from confirm import designs,SEED,sample
    hashes=read(ROOT/'confirmed'/'scene_hashes.csv')
    results=[];measurements=[]
    for i,params in enumerate(designs(n=128,seed=SEED)):
        values=sample(*params)
        assert hashlib.sha256(b''.join(x.tobytes() for x in values)).hexdigest()==hashes[i]['digest']
        x,h,plans,y,labels,c,state=values
        results.append(extract(x[0],plans[0],y))
        for j,k in combinations(range(10),2):
            d=state[j]-state[k]
            measurements.append(dict(scene=i,j=j,k=k,pixels=int(np.any(y[j]!=y[k],axis=2).sum()),
                T=float(np.linalg.norm(d[2:4])),agent=float(np.linalg.norm(d[:2])),
                degrees=float(abs((d[4]+np.pi)%(2*np.pi)-np.pi)*180/np.pi)))
    write(folder/'separations.csv',measurements)
    np.save(folder/'features.npy',np.stack(results))
def pilot():
    with np.load(ROOT/'arena'/'scenes.npz') as data:
        fit=np.stack([extract(x[0],a[0],t[0]) for x,a,t in zip(data['context'],data['commands'],data['target'])])
    delta=np.stack([fit[:,j]-fit[:,[k for k,q in enumerate(PLANS) if q[-1]==p[-1] and k!=j]].mean(1)
                  for j,p in enumerate(PLANS)],axis=1)
    sd=delta.std(axis=(0,1))
    return delta.mean(0)/sd**2
def run(folder):
    proto=pilot()
    scenes=read(ROOT/'ablation/results/scenes.csv')
    features=np.load(folder/'features.npy',allow_pickle=False)
    dist=dict(np.load(ROOT/'ordered_d.npz',allow_pickle=False))
    sep=read(folder/'separations.csv')
    methods=['prototype','forward','A','B','A_same','B_same','A_random','B_random','random_gap','A_average','B_average','average_gap']
    U=12
    sums=defaultdict(list);fields=defaultdict(list);part=defaultdict(list)
    for s,(r,x) in enumerate(zip(scenes,features,strict=True)):
        rgb,t,u=(r[k+'_labels'] for k in ('rgb','T','agent'))
        S={}
        for jj,(i,j) in enumerate(combinations(range(10),2)):
            raw=sep[s*45+jj]
            assert (s,i,j)==tuple(int(raw[v]) for v in ('scene','j','k'))
            if rgb[i]==rgb[j]:continue
            part['both' if t[i]!=t[j] and u[i]!=u[j] else 'T' if t[i]!=t[j] else 'other'].append(raw)
            def point(v):return U if v>0 else U//2 if v==0 else 0
            def image_score(feature):
                return sum(point((x[a]-x[b])@feature[a]) for a,b in ((i,j),(j,i)))
            first=np.zeros_like(proto);first[:,1]=proto[:,1]
            Z=[image_score(proto),image_score(first)]
            original=[];same=[];rand=[];avg=[]
            for m in ['push','latent']:
                d=dist[m][s]
                z=[point(d[a,b]-d[a,a]) for a,b in ((i,j),(j,i))]
                original.append(sum(z));same.append(2*U*int(sum(z)==U))
                q=[];v=[]
                for a,b in ((i,j),(j,i)):
                    P=[l for l,p in enumerate(PLANS) if p[-1]==PLANS[a][-1]]
                    w=d[P,b]-d[P,a]
                    assert not np.any(w==0)
                    q.append(sum(point(diff) for diff in w)//len(w))
                    v.append(point(w.sum()))
                rand.append(sum(q));avg.append(sum(v))
            S[i,j]=(*Z,*original,*same,*rand,rand[0]-rand[1],*avg,avg[0]-avg[1])
            if t[i]!=t[j] and u[i]==u[j]:fields['T_agent'].append(S[i,j])
        for name,g,y in [('RGB',[0]*10,rgb),('T_agent',u,t),('RGB_last',[p[-1] for p in PLANS],rgb)]:
            sums[name].extend(cell(g,y,S))
    out=sum((collect(k,v,methods,2*U) for k,v in sums.items()),[])
    write(folder/'controls.csv',out)
    for r in out:print(r['view'],r['metric'],*[round(100*float(v),2) for v in list(r.values())[4:]])
    d=[]
    for k,rows in part.items():
        print(k,len(rows))
        for field in ('pixels','T','agent','degrees'):
            v=np.array([float(r[field]) for r in rows]);q=np.quantile(v,[.1,.5,.9])
            d.append(dict(group=k,n=len(rows),field=field,p10=q[0],median=q[1],p90=q[2]))
            print(field,q)
    write(folder/'strength.csv',d)
    print('860 pairs',np.mean(fields['T_agent'],0)/24)
if __name__=='__main__':
    pa=argparse.ArgumentParser(description=__doc__)
    pa.add_argument('--out',type=Path,default=ROOT/'visual')
    pa.add_argument('--generate',action='store_true')
    a=pa.parse_args()
    if a.generate:
        a.out.mkdir(parents=True,exist_ok=True)
        measure(a.out)
    run(a.out)
