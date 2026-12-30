"""Second-panel rendering separation replay. No inference."""
from transport import *
import hashlib,numpy as np
def generate(path):
    from confirm import sample,designs
    import replicate
    data=read(ROOT/'replication/scenes.csv');ans=[]
    for i,params in enumerate(designs(n=128,seed=replicate.SEED)):
        a=sample(*params)
        assert hashlib.sha256(b''.join(v.tobytes() for v in a)).hexdigest()==data[i]['digest']
        rgb,S=a[3],a[-1]
        for j,k in itertools.combinations(range(10),2):
            delta=S[j]-S[k]
            ans.append(dict(scene=i,j=j,k=k,pixels=int((rgb[j]!=rgb[k]).any(2).sum()),
                T=float(np.linalg.norm(delta[2:4])),agent=float(np.linalg.norm(delta[:2])),
                degrees=float(abs((delta[4]+np.pi)%(2*np.pi)-np.pi)*180/np.pi)))
    write(path/'separations.csv',ans)
def stats(folder,out):
    rows=[]
    for d,s in [(ROOT/'visual',ROOT/'ablation/results/scenes.csv'),(folder,ROOT/'replication/scenes.csv')]:
        H=read(s);active={int(r['scene']) for r in read(ROOT/'visual'/'switch_scenes.csv')} if d==ROOT/'visual' else {int(r['scene']) for r in read(ROOT/'replication/switch_scenes.csv')}
        for f in ('pixels','T','agent','degrees'):
            M=defaultdict(list);X=defaultdict(list)
            for r in read(d/'separations.csv'):
                i,j,k=(int(r[u]) for u in ('scene','j','k'))
                t=H[i]['T_labels'];a=H[i]['agent_labels']
                if a[j]==a[k] and t[j]!=t[k]:M[i].append(float(r[f]))
                if PLANS[j][-1]!=PLANS[k][-1]:X[i].append(float(r[f]))
            m=sum(M.values(),[]);x=sum(X.values(),[])
            rows.append(dict(panel=('first' if d==ROOT/'visual' else 'second'),measure=f,
                        M_min=min(m),M_max=max(m),X_min=min(x),X_max=max(x),
                        smallest_within_scene_gap=min(min(X[i])-max(M[i]) for i in active)))
    write(out/'scales.csv',rows)
    for r in rows:print(r)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--generate',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'replication')
    a=p.parse_args()
    if a.generate:generate(a.out)
    stats(a.out if a.generate else ROOT/'replication',a.out)
