"""Exposed delay transfer with an original, unadapted three-frame LeWM.
The no-delay positive control is an auxiliary six-way endpoint task.
"""
import argparse,json,hashlib,time
from pathlib import Path
import numpy as np
import torch
from frozen import WM,images,encode,forward
from push import write
from fractions import Fraction
D=Path(__file__).resolve().parents[1]/'bench'
PROXY=([.003093416104093194,-.05298253893852234],[.8675478100776672,.868638813495636])
NORMS={'proxy':PROXY,'raw':([0.,0.],[1.,1.]),'half':([0.,0.],[.5,.5])}

def codes(cache,model):
    codes=[]; directions=[];names=[]
    group=[]
    for line in (D/'delay.txt').read_text().splitlines():
        rel,n,digest=line.split()
        path=cache/Path(rel).name
        assert hashlib.sha256(path.read_bytes()).hexdigest()==digest
        with np.load(path,allow_pickle=False) as f:
            frames=f['true_future_pixels'][:6,0][::-1].copy()
            assert np.all(frames[0]==f['query_pixels'])
            group.extend(list(frames))
            directions.append(f['action_blocks'][6,0])
            names.append(path.name)
        if len(group)==72:
            codes.append(encode(model,np.stack(group),8).numpy())
            group=[]
    assert len(names)==300 and len(group)==0
    return np.concatenate(codes).reshape(300,6,192),np.array(directions),names

def arguments(enc,pdir,kind,law,norm):
    # Already-checked pixel partition: h3 is [max(d-5,0),0,0].
    # Work on observations only. Predictions are reused within identical cells.
    z=torch.tensor(enc)
    k=6 if kind=='suffix' else 1
    x=torch.stack([z[:,:k],z[:,0:1].expand(-1,k,-1),z[:,0:1].expand(-1,k,-1)],dim=2)
    ps=list(law)
    a=torch.zeros(len(enc),len(ps),3,5,2)
    for i,s in enumerate(ps):a[:,i,-1]=torch.tensor(pdir)[:,None]*torch.tensor(list(map(int,s)))[None,:,None]
    mean,sd=map(torch.tensor,NORMS[norm])
    cmd=((a-mean)/sd)[:,None].expand(-1,k,-1,-1,-1,-1).reshape(-1,3,10)
    return x[:,:,None].expand(-1,-1,len(ps),-1,-1).reshape(-1,3,192),cmd,k

def run(args):
    torch.set_num_threads(4)
    start=time.perf_counter()
    model=WM(args.weights,'room')
    args.out.mkdir(exist_ok=True,parents=True)
    file=args.out/'room_codes.npz'
    if args.from_cache:
        with np.load(file) as f:enc,pdir,names=f['emb'],f['dir'],f['case']
    else:
        enc,pdir,names=codes(args.cache,model)
        np.savez_compressed(file,emb=enc,dir=pdir,case=names)
    print('codes',enc.shape,time.perf_counter()-start,flush=True)
    laws={'repeat':{'11111':'1'},'timing':json.loads((D/'data/timing5.json').read_text()),
          'instant':{'1'*m+'0'*(5-m):'1/6' for m in range(6)}}
    data=[]
    for norm in NORMS:
        for scheme,law in laws.items():
            if scheme=='timing' and norm!='proxy':continue
            for kind in (['current'] if scheme=='instant' else ['suffix','current']):
                z,c,k=arguments(enc,pdir,kind,law,norm)
                out=forward(model,z,c).numpy().reshape(len(enc),k,len(law),192)
                # Lowest delay wins ties. Future image table is not an input to prediction.
                err=np.mean((out[:,:,:,None,:].astype(float)-enc[:,None,None,::-1,:])**2,-1)
                preds=5-err.argmin(-1)
                w=np.array([6]*5+[1]*6)/36
                if scheme=='instant':w=np.eye(11)[0]
                ix=np.maximum(np.arange(11)-5,0) if k==6 else np.zeros(11,int)
                total=0
                for j,(plan,q) in enumerate(law.items()):
                    y=np.array([plan[:max(0,5-d)].count('1') for d in range(11)])
                    ans=preds[:,ix,j]
                    scores=(ans==y).astype(float)@w
                    total+=float(Fraction(q))*scores.mean()
                    for i in range(len(enc)):
                        data.append(dict(scene=i,norm=norm,scheme=scheme,view=kind,plan=plan,
                           prediction=''.join(map(str,ans[i])),weighted_hit=f'{scores[i]:.10f}'))
                print(norm,scheme,kind,total,round(time.perf_counter()-start,1),flush=True)
    write(args.out/'room.csv',data)
if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('weights','cache','out'):ap.add_argument(name,type=Path)
    ap.add_argument('--from-cache',action='store_true')
    run(ap.parse_args())
