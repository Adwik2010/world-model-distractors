"""One additional fixed development replication. Keep separate from the approved primary."""
import sys,json,hashlib
from pathlib import Path
from transport import ROOT,PLANS,read,write
from visualprobe import extract,pilot
import numpy as np
from fractions import Fraction as F
import switch
from itertools import combinations
from matchtest import design,envelope
from collections import defaultdict
N=128
SEED=2026122911
def generate(weights,out):
    import torch, confirm
    from ablation.components import sample,classes
    confirm.frozen_check()
    torch.set_num_threads(4)
    nets={m:confirm.WM(weights,m) for m in ['push','latent']}
    codes={m:[] for m in nets}
    batch=[];meta=[];features=[]
    old={r['digest'] for r in read(ROOT/'confirmed'/'scene_hashes.csv')}
    for i,params in enumerate(confirm.designs(n=N,seed=SEED)):
        data,_,parts=sample(*params)
        digest=hashlib.sha256(b''.join(x.tobytes() for x in data)).hexdigest()
        assert digest not in old
        old.add(digest)
        x,h,a,y,l,c,state=data
        feat=extract(x[0],a[0],y)
        features.append(feat)
        letters=lambda z:''.join(map(str,z))
        meta.append(dict(scene=i,digest=digest,rgb_labels=letters(l[0]),T_labels=letters(classes(parts['T'])),
                     agent_labels=letters(classes(parts['agent'])),contact=int((c>0).sum())))
        batch.append(data)
        if len(batch)<8:continue
        x,h,a,y,l=confirm.batch(batch)[:5]
        imgs=np.concatenate([x.reshape(-1,224,224,3),y.reshape(-1,224,224,3)])
        for m,net in nets.items():
            pred,tgt=confirm.evaluate(net,confirm.encode(net,imgs,8).numpy(),h,a,l)
            for k in range(8):
                v=pred['ordered'][k,0].astype(float)
                t=tgt[k,0,l[k,0]].astype(float)
                codes[m].append(((v[:,None]-t[None])**2).mean(-1))
        batch=[]
        print('processed',i+1,flush=True)
    assert len(meta)==N and not batch
    write(out/'scenes.csv',meta)
    np.save(out/'features.npy',np.stack(features))
    np.savez_compressed(out/'ordered_d.npz',**{m:np.stack(c) for m,c in codes.items()})

def matched(rows,dists,feat,sgn):
    proof=[]
    for i,r in enumerate(rows):
        t,u,y=r['T_labels'],r['agent_labels'],r['rgb_labels']
        g=defaultdict(list)
        x=feat[i,:,1]
        for j,k in enumerate(u):g[k].append(j)
        s=np.zeros((3,5),dtype=int)
        mass=0
        for group in g.values():
            labels=[t[j] for j in group]
            n,arrows=design(labels)
            if n==0:continue
            mass+=n
            scores={}
            for j,k in combinations(range(len(group)),2):
                if labels[j]==labels[k]:continue
                p,q=group[j],group[k]
                assert y[p]!=y[q]
                def score(a,b):
                    v=sgn[a]*(x[a]-x[b])
                    return 1 if v==0 else 2*int(v>0)
                a,b=[sum(2*int(d[p,p]<d[p,q])+int(d[p,p]==d[p,q]) for p,q in ((p,q),(q,p)))
                        for d in (dists[m][i] for m in ['push','latent'])]
                c=score(p,q)+score(q,p)
                scores[j,k]=[a,b,c,c-a,c-b]
            m,L,H=envelope(labels,scores)
            s[0]+=L;s[2]+=H
            for j,k in arrows:s[1]+=scores[min(j,k),max(j,k)]
        proof.append(dict(scene=i,mass=mass,**{j+'_'+z:int(s[k,l]) for k,j in enumerate(['min','fixed','max'])
                for l,z in enumerate(['A','B','control','vsA','vsB'])}))
    return proof

def audit(out,check):
    panel=read(out/'scenes.csv')
    D=dict(np.load(out/'ordered_d.npz'));X=np.load(out/'features.npy')
    assert [int(r['scene']) for r in panel]==list(range(N))
    assert all(d.shape==(N,10,10) and np.isfinite(d).all() for d in D.values())
    sgn=np.sign(pilot()[:,1]).astype(int).tolist()
    proof=matched(panel,D,X,sgn)
    assert all(r['mass']<=10 for r in proof)
    n=sum(r['mass'] for r in proof)
    result=dict(seed=SEED,scenes=N,any_pairs=sum(r['mass']>0 for r in proof),mass=n)
    for k in list(proof[0])[2:]:result[k]=str(F(sum(r[k] for r in proof),4*n)) if n else 'undefined'
    print(result)
    if check:
        assert result==json.loads((out/'pairs.json').read_text())
        assert read(out/'pair_cells.csv')==[{k:str(v) for k,v in r.items()} for r in proof]
    else:
        (out/'pairs.json').write_text(json.dumps(result,indent=2))
        write(out/'pair_cells.csv',proof)
    switch.run(out,check,scene_file=out/'scenes.csv',distance_file=out/'ordered_d.npz')
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path);p.add_argument('--generate',type=Path)
    a=p.parse_args()
    if a.generate:
        lock=json.loads((ROOT/'REPLICA_LOCK.json').read_text())
        for f,h in lock.items():assert hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==h
        a.out.mkdir(parents=True,exist_ok=False)
        generate(a.generate,a.out)
    audit(a.out,a.generate is None)
