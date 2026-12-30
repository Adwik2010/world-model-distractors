"""Frozen PushT study. Generate only the independent 128-scene bank after locking.
No data draws on import. Primary outputs are complete scene-level predictions.
"""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from arena.build import Arena,PROGRAM,designs
from push import evaluate,measure,write
from frozen import WM,encode
N=128
SEED=2026122907
BATCH=8
ROOT=Path(__file__).resolve().parent

def frozen_check():
    lock=json.loads((ROOT/'LOCK.json').read_text())
    for p,h in lock.items():
        if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h:raise ValueError('lock mismatch '+p)

def sample(init,h,plans):
    ref=Arena()
    ref.reset(*init)
    x=[ref.rgb()]
    for cmd in h:
        ref.execute(cmd)
        x.append(ref.rgb())
    y=[];classes={};labels=[];contacts=[];states=[]
    for cmd in plans[0]:
        a=Arena()
        a.reset(*init)
        a.execute(h.reshape(10,2))
        assert np.array_equal(a.state(),ref.state())
        states.append(a.execute(cmd))
        y.append(a.rgb())
        contacts.append(a.contacts)
        labels.append(classes.setdefault(y[-1].tobytes(),len(y)-1))
    return np.stack(x),h,plans[:1],np.stack(y),np.array([labels]),np.array(contacts),np.stack(states)
def batch(rows):
    return [np.stack(x) for x in zip(*rows)]
def test(fits,x,h,a,y,labels):
    rgb=np.concatenate([x.reshape(-1,224,224,3),y.reshape(-1,224,224,3)])
    for name,net in fits.items():
        embeds=encode(net,rgb,batch=8).numpy()
        pred,tgt=evaluate(net,embeds,h,a,labels)
        yield name,measure(name,'cpu',labels,PROGRAM,pred,tgt)

def evalue(x,mu):
    # x in [-1,1], tested null mean <= mu, pre-specified equal mixture of four bets.
    f=(x[:,None]-mu)/(1.+mu)*np.array([.25,.5,.75,1.])[None,:]+1
    return float(np.mean(np.maximum(f,0).prod(0)))
def lower(x,alpha=.0125):
    l,h=-1.,1.
    for i in range(50):
        m=(l+h)*.5
        if evalue(x,m)>=1/alpha:l=m
        else:h=m
    return l

def stats(records):
    r={}
    for name in ('push','latent'):
        def values(key):
            a=[row for row in records if row['model']==name and row['mode']==key]
            assert [int(row['scene']) for row in a]==list(range(N))
            return np.array([int(row['hits']) for row in a],int)
        a=values('ordered'); b=values('pooled')
        x=(a-b)/10.
        rng=np.random.default_rng(2026122908)
        means=np.concatenate([x[rng.integers(0,N,size=(2000,N))].mean(1) for _ in range(50)])
        r[name]=dict(hits=int(a.sum()),pooled_hits=int(b.sum()),mean_gain=float(x.mean()),
            wins=int(sum(x>0)),ties=int(sum(x==0)),losses=int(sum(x<0)),
            paired_975=[lower(x),-lower(-x)],e_at_zero=evalue(x,0),
            boot_975=np.quantile(means,[.0125,.9875]).tolist())
    return r
def run(weights,out):
    frozen_check()
    torch.set_num_threads(4)
    if (out/'confirm.csv').exists():raise FileExistsError('use a fresh output directory')
    out.mkdir(exist_ok=True,parents=True)
    fits={k:WM(weights,k) for k in ('push','latent')}
    rows=[];records=[];meta=[];t=time.perf_counter()
    for i,params in enumerate(designs(n=N,seed=SEED)):
        values=sample(*params)
        meta.append(dict(scene=i,digest=hashlib.sha256(b''.join(x.tobytes() for x in values)).hexdigest(),
          contacts=','.join(map(str,values[5])),classes=len(set(values[4].ravel()))))
        rows.append(values)
        if len(rows)<BATCH:continue
        obs=batch(rows)
        for model,z in test(fits,*obs[:5]):
            for r in z:r['scene']+=i+1-BATCH
            records.extend(z)
        rows=[]
        print('processed',i+1,'elapsed seconds',round(time.perf_counter()-t,1),flush=True)
    assert len(records)==N*2*6 and not rows
    write(out/'confirm.csv',records)
    write(out/'scene_hashes.csv',meta)
    results=stats(records)
    (out/'primary.json').write_text(json.dumps(results,indent=2)+'\n')
    print(json.dumps(results,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('weights',type=Path);parser.add_argument('out',type=Path)
    args=parser.parse_args()
    run(args.weights,args.out)
