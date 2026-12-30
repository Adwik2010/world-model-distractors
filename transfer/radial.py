"""Adversarial post hoc shortcut audit across both already exposed panels."""
from transport import *
from matchtest import design,envelope
from utility import fixed_switch as fs
import numpy as np

def choose(first, image_a, image_b, plan):
    # Independent model-free decision function. No scene ID or competing plan.
    blue=first[:,:,2].astype(int)-first[:,:,0].astype(int)>100
    center=np.argwhere(blue).mean(0)
    def radius(x):
        block=(x==[119,136,153]).all(2)|(x==[143,163,184]).all(2)
        return np.linalg.norm(np.argwhere(block).mean(0)-center)
    a,b=radius(image_a),radius(image_b)
    if a==b:return None
    farther=plan[-1]=='0' if abs(a-b)>1 else plan[-2:]=='11'
    return int((a>b)!=farther)

def analyse(out):
    records=[];comparison=[];scales=[];stricter=[]
    for panel in ['visual','replication']:
        sf,dd=(ROOT/'ablation/results/scenes.csv',ROOT/'ordered_d.npz') if panel=='visual' else (ROOT/panel/'scenes.csv',ROOT/panel/'ordered_d.npz')
        H=read(sf)
        features=np.load(ROOT/panel/'features.npy')
        bank=fs.pusht(sf,dd)
        tables={'A':{},'B':{}}
        scores=[];sep=defaultdict(list)
        for i,r in enumerate(H):
            X=np.hypot(features[i,:,1],features[i,:,2])
            values={}
            items={k:{} for k in tables}
            for (z,j,k),(a,b) in bank[i].items():
                delta=abs(X[j]-X[k]);sep[z].append(delta)
                assert (z=='M')==(delta<=1) and delta>0
                def success(u,v):
                    larger=PLANS[u][-1]=='0' if delta>1 else PLANS[u][-2:]=='11'
                    return int(larger==(X[u]>X[v]))
                h=success(j,k)+success(k,j)
                last=sum(int((PLANS[u][-1]=='0')==(X[u]>X[v])) for u,v in [(j,k),(k,j)])
                assert (last==2 and h==2) if z=='X' else last==1
                for model,m in zip(('A','B'),(a,b)):items[model][z,j,k]=(F(h,2),m)
                values[j,k]=(h,int(a*2),int(b*2),h-int(a*2),h-int(b*2))
            for m in tables:tables[m][i]=items[m]
            scores.append(values)
        for z,vals in sep.items():
            scales.append(dict(panel=panel,test=z,n=len(vals),low=min(vals),high=max(vals)))
        for m,nodes in tables.items():
            for s in fs.summarize(nodes):
                comparison.append(dict(panel=panel,competitor=m,**s))
        two={i:{z:r for z,r in edges.items() if z[0]=='X' or PLANS[z[1]][-2:]==PLANS[z[2]][-2:]} for i,edges in bank.items()}
        stricter.extend([dict(panel=panel,**r) for r in fs.summarize(two)])
        for mask in itertools.product('01',repeat=5):
            key=''.join(mask);mass=0;L=np.zeros(5,int);U=L.copy();nscenes=0;oracle=0;common=0;active=0
            for i,r in enumerate(H):
                group=defaultdict(list)
                for j,p in enumerate(PLANS):
                    view=''.join(z for b,z in zip(key,p) if b=='1')
                    group[r['agent_labels'][j],view].append(j)
                new=0;split=[0,0]
                for g in group.values():
                    y=[r['T_labels'][j] for j in g]
                    oracle+=max(Counter(y).values())
                    if len(set(y))==1:continue
                    w={(a,b):scores[i][g[a],g[b]] for a,b in itertools.combinations(range(len(g)),2) if y[a]!=y[b]}
                    n,lo,hi=envelope(y,w)
                    new+=n;L+=lo;U+=hi;split[int(PLANS[g[0]][-1])]+=n
                nscenes+=int(new>0);mass+=new;common+=2*min(split);active+=int(min(split)>0)
            row=dict(panel=panel,observed=key,scenes=nscenes,mass=mass,T_oracle=oracle,common_mass=common,common_scenes=active)
            for j,name in enumerate(('radial','A','B','vsA','vsB')):
                for label,v in [('low',L),('high',U)]:row[name+'_'+label]=str(F(int(v[j]),2*mass)) if mass else 'undefined'
            records.append(row)
            if key in ('00000','00001','00010','00011','00111','01111'):print(row)
    write(out/'radial_switch.csv',comparison);write(out/'radial_ranges.csv',scales);write(out/'views32.csv',records)
    write(out/'strict.csv',stricter)
    print(scales)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'visual')
    analyse(p.parse_args().out)
