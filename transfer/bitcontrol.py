"""Post hoc image checks and fixed-exposure stress tests on the two saved panels."""
import numpy as np
from itertools import combinations
from fractions import Fraction as F
from collections import Counter
from transport import ROOT,PLANS,read,write
from utility import fixed_switch as fs
from visualprobe import pilot
from pathlib import Path
import argparse,hashlib

def raw(out):
    # Independently measure projected coordinates from visible pixels and the actual query's commands.
    from confirm import sample,designs,SEED
    import replicate
    table=[]
    for key,seed,source in [('visual',SEED,'confirmed/scene_hashes.csv'),('replication',replicate.SEED,'replication/scenes.csv')]:
        rows=read(ROOT/source)
        for i,p in enumerate(designs(n=128,seed=seed)):
            values=sample(*p)
            assert hashlib.sha256(b''.join(v.tobytes() for v in values)).hexdigest()==rows[i]['digest']
            _,_,a,t,_,_,_=values
            sums=a[0].sum(1)
            assert np.array_equal(sums,np.tile(sums[0],(10,1)))
            aim=sums[0]/np.linalg.norm(sums[0])
            for j,im in enumerate(t):
                rgb=im.astype(np.int32)
                packed=65536*rgb[:,:,0]+256*rgb[:,:,1]+rgb[:,:,2]
                y,x=np.where((packed==0x778899)|(packed==0x8fa3b8))
                table.append(dict(panel=key,scene=i,plan=PLANS[j],n=len(x),sx=int(x.sum()),sy=int(y.sum()),
                                  dx=float(aim[0]),dy=float(aim[1])))
            if i%32==31:print(key,i+1,flush=True)
    write(out/'pixel_sums.csv',table)
def run(folder,out):
    counts=read(folder/'pixel_sums.csv')
    sign=np.sign(pilot()[:,1]).astype(int)
    summaries=[];losses=[]
    for k,key in enumerate(('visual','replication')):
        src=ROOT/key
        sf,dd=(ROOT/'ablation/results/scenes.csv',ROOT/'ordered_d.npz') if k==0 else (src/'scenes.csv',src/'ordered_d.npz')
        bank=fs.pusht(sf,dd)
        v=np.load(src/'features.npy')[:,:,1]
        target={r['metric']:r for r in read(src/'switch.csv')}
        G={'M':[],'X':[]}
        totals=Counter()
        pp={}
        slope={}
        for i,edges in bank.items():
            rows=counts[(128*k+i)*10:(128*k+i+1)*10]
            assert all((r['panel'],int(r['scene']),r['plan'])==(key,i,p) for p,r in zip(PLANS,rows,strict=True))
            x=np.array([(float(r['dx'])*int(r['sx'])+float(r['dy'])*int(r['sy']))/int(r['n']) for r in rows])
            assert max(abs((x-x[0])-(v[i]-v[i,0])))<1e-10
            g={}
            for e,(a,b) in edges.items():
                z,j,l=e
                diff=x[j]-x[l]
                assert diff!=0
                def bit(u):return -1 if PLANS[u][-1]=='1' else 1
                def choose(u,w):return int((x[u]-x[w])*(bit(u) if abs(x[u]-x[w])>1 else sign[u])>0)
                g[e]=(F(choose(j,l)+choose(l,j),2),b)
                G[z].append(abs(diff))
                totals[z,'bit']+=int(bit(j)*diff>0)+int(bit(l)*diff<0)
                totals[z,'gate']+=int(2*g[e][0])
                if z=='X':
                    assert bit(j)*diff>1 and bit(l)*diff< -1
                else:assert abs(diff)<1 and bit(j)==bit(l)
            pp[i]=g
            n,values=fs.solve(g)
            if n:slope[i]=(n,values['within_gap','low'])
        report={q['metric']:q for q in fs.summarize(pp)}
        for h in ('low','high'):
            assert report['within_gap'][h]==target['centroid_minus_B_within'][h]
            assert report['A_cross'][h]=='1'
        for z,A in G.items():
            summaries.append(dict(panel=key,test=z,comparisons=len(A),min_gap=min(A),max_gap=max(A),
                             bit_hits=totals[z,'bit'],combined_hits=totals[z,'gate'],queries=2*len(A),
                             combined_minus_B_min=report['within_gap' if z=='M' else 'cross_gap']['low']))
        m=sum(q[0] for q in slope.values())
        gain=sum(q[1] for q in slope.values())
        for i in bank:
            n,d=slope.get(i,(0,0))
            losses.append(dict(panel=key,removed=i,mass=m-n,within_low=str((gain-d)/(m-n))))
        print(key,sum(F(l['within_low'])<=0 for l in losses if l['panel']==key),'nonpositive deletions')
    for q in summaries:print(q)
    write(out/'bit.csv',summaries);write(out/'delete_scene.csv',losses)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--generate',action='store_true')
    p.add_argument('--out',type=Path,default=ROOT/'visual')
    opt=p.parse_args()
    if opt.generate:raw(opt.out)
    run(opt.out if opt.generate else ROOT/'visual',opt.out)
