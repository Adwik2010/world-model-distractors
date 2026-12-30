"""Frozen PushT transfer. Separate target encoding and no candidates at prediction time."""
from pathlib import Path
import time,sys,csv,argparse
import numpy as np
import torch
from frozen import WM,encode,forward

MEAN=torch.tensor([-0.007812755182385445,0.006860560737550259])
STD=torch.tensor([0.20824122428894043,0.20649132132530212])
def write(file,data):
    with file.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)

def evaluate(wm,emb,hist,future,labels):
    n,arms,count=labels.shape
    ctx=torch.as_tensor(emb[:n*3]).reshape(n,3,192)
    target=emb[n*3:].reshape(n,arms,count,192)
    pred={}
    # Predict the next embedding with history and raw proposed slots only.
    for mode in ['ordered','pooled','reverse','last','unscaled']:
        q=torch.tensor(future,dtype=torch.float32)
        h=torch.tensor(hist,dtype=torch.float32)
        if mode=='reverse':q=q.flip(3)
        if mode=='pooled':
            # In the matched arm, same total at every order. Remove numerical traces of ordering.
            q=q.double().mean(3,keepdim=True).float().expand_as(q).clone()
            if not torch.equal(q[:,0],q[:,0,:1].expand_as(q[:,0])):raise ValueError('future means disagree')
        action=torch.cat([h[:,None,None].expand(-1,arms,count,-1,-1,-1),q.unsqueeze(3)],dim=3)
        if mode!='unscaled':action=(action-MEAN)/STD
        z=ctx[:,None,None].expand(-1,arms,count,-1,-1)
        if mode=='last':
            z=z[:,:,:,-1:].expand_as(z)
            idle=(torch.zeros(2)-MEAN)/STD
            action[:,:,:,:2]=idle
        raw=forward(wm,z.reshape(-1,3,192),action.reshape(-1,3,10))
        pred[mode]=raw.numpy().reshape(n,arms,count,192)
    pred['persist']=np.broadcast_to(ctx.numpy()[:,None,None,-1,:],target.shape)
    return pred,target

def measure(name,backend,y,program,pred,tgt):
    n,arms,count=y.shape
    records=[]
    for i in range(n):
        for a in range(arms):
            group=y[i,a].astype(int)
            t=tgt[i,a].astype('float64')
            for j in range(count):
                assert np.max(abs(t[j]-t[group[j]]))<1e-4
            # Collapse duplicate target images to their first-appearance embedding.
            t=t[group]
            assert len(np.unique(t,axis=0))==len(np.unique(group))
            moments=np.array([sum(j for j,x in enumerate(p) if x=='1') for p in program])
            j,k=np.triu_indices(count,1)
            different=group[j]!=group[k]
            matched=(moments[j]==moments[k])&(a==0)
            for m,v in pred.items():
                z=v[i,a].astype('float64')
                if m in ('persist','pooled') and a==0:
                    assert np.max(abs(z-z[:1]))<5e-5
                    z=z[[0]*count]
                dist=((z[:,None]-t[None])**2).mean(-1)
                answers=group[dist.argmin(-1)]
                wins=answers==group
                dot=((z[j]-z[k])*(t[j]-t[k])).sum(-1)
                r=dict(model=name,backend=backend,scene=i,arm=('timing','direction')[a],mode=m,
                       classes=len(set(group)),modal=max(np.bincount(group)),hits=int(sum(wins)),
                       answers=''.join(map(str,answers)),labels=''.join(map(str,group)))
                for subset,key in [(different,'all'),(different&matched,'moment')]:
                    idx=dot[subset]
                    r[key+'_pairs']=len(idx)
                    r[key+'_win']=int(sum(idx>1e-10))
                    r[key+'_tie']=int(sum(np.abs(idx)<=1e-10))
                r['mse']=format(np.diag(dist).mean(),'.10g')
                r['dot_sign']=''.join('x' if not d else ('0' if abs(s)<=1e-10 else ('+' if s>0 else '-')) for s,d in zip(dot,different))
                records.append(r)
    return records
def run(weights,archive,out,gpu=None,names=('push','latent')):
    torch.set_num_threads(4)
    with np.load(archive,allow_pickle=False) as f:
        hist,fut,labels,p=f['history'],f['commands'],f['rgb_class'],f['program']
        rgb=np.concatenate([f['context'].reshape(-1,224,224,3),f['target'].reshape(-1,224,224,3)])
    out.mkdir(parents=True,exist_ok=True)
    for name in names:
        t=time.time()
        model=WM(weights,name)
        emb=encode(model,rgb).numpy() if gpu is None else np.load(gpu/(name+'-gpu.npy'))
        backend='cpu' if gpu is None else 'dml'
        pred,target=evaluate(model,emb,hist,fut,labels)
        rows=measure(name,backend,labels,p,pred,target)
        write(out/f'{name}_{backend}.csv',rows)
        np.savez_compressed(out/f'{name}_{backend}.npz',emb=emb,**pred)
        for a in ('direction','timing'):
            for key in pred:
                r=[x for x in rows if x['mode']==key and x['arm']==a]
                print(name,a,key,*(sum(x[k] for x in r) for k in ('hits','modal','all_win','all_pairs','moment_win','moment_pairs')))
        print('seconds',round(time.time()-t,2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('weights',type=Path);p.add_argument('scenes',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--gpu',type=Path)
    args=p.parse_args()
    run(args.weights,args.scenes,args.out,args.gpu)
