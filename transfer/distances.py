"""Data for secondary, balanced two-target retrieval. Recreate original forward passes."""
from pathlib import Path
import numpy as np
import hashlib,torch,sys
from transport import load,read,ROOT
from confirm import batch,sample,BATCH,designs,SEED,N,WM,evaluate,encode,frozen_check
def run(weights,out):
    frozen_check()
    torch.set_num_threads(4)
    gold={(r['model'],int(r['scene'])):r for r in load('confirmation') if r['mode']=='ordered'}
    hashes=read(ROOT/'confirmed'/'scene_hashes.csv')
    wm={k:WM(weights,k) for k in ['push','latent']}
    bank={m:[] for m in wm}
    buf=[]
    for i,args in enumerate(designs(n=N,seed=SEED)):
        case=sample(*args)
        assert hashlib.sha256(b''.join(x.tobytes() for x in case)).hexdigest()==hashes[i]['digest']
        buf.append(case)
        if len(buf)<BATCH:continue
        x,h,plans,y,labels=batch(buf)[:5]
        images=np.concatenate([x.reshape(-1,224,224,3),y.reshape(-1,224,224,3)])
        for k,net in wm.items():
            pred,tgt=evaluate(net,encode(net,images,8).numpy(),h,plans,labels)
            for j,s in enumerate(range(i+1-BATCH,i+1)):
                a=labels[j,0]
                p=pred['ordered'][j,0].astype(float)
                z=tgt[j,0,a].astype(float)
                d=((p[:,None]-z[None])**2).mean(-1)
                assert ''.join(map(str,a[d.argmin(1)]))==gold[k,s]['answers']
                bank[k].append(d)
        buf=[]
        print('verified',i+1,flush=True)
    assert not buf
    with out.open('xb') as f:np.savez_compressed(f,**{k:np.array(v) for k,v in bank.items()})
if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]))
