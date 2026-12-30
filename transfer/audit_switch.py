"""Dual solver, fixed exposure and deletion checks. Replays LP and assignment independently."""
from transport import *
import robust, numpy as np,hashlib
from utility import fixed_switch as fs
import switch,replicate
from itertools import combinations
from matchtest import design

def main(out):
    for p,h in json.loads((ROOT/'REPLICA_LOCK.json').read_text()).items():
        assert hashlib.sha256((ROOT/p).read_bytes()).hexdigest()==h
    draws=read(ROOT/'confirmed'/'scene_hashes.csv')+read(ROOT/'replication'/'scenes.csv')
    assert len(draws)==len({a['digest'] for a in draws})==256
    assert all(int(r['contact'])==10 for r in draws[128:])
    sg,C=robust.signs()
    result=[]
    for phase in ('visual','replication'):
        print(phase,flush=True)
        folder=ROOT/phase
        sf,dd=(ROOT/'ablation/results/scenes.csv',ROOT/'ordered_d.npz') if phase=='visual' else (folder/'scenes.csv',folder/'ordered_d.npz')
        if phase=='visual':switch.run(folder,True)
        else:replicate.audit(folder,True)
        panel=fs.pusht(sf,dd)
        fs.verify(fs.summarize(panel),folder/'switch.csv')
        recorded={int(a['scene']):int(a['mass']) for a in read(folder/'switch_scenes.csv')}
        assert len(recorded)==len(read(folder/'switch_scenes.csv'))
        info=read(sf);x=np.load(folder/'features.npy')[:,:,1]
        for i,edges in panel.items():
            u,t=info[i]['agent_labels'],info[i]['T_labels']
            g=defaultdict(list)
            for a,key in enumerate(u):g[key].append(t[a])
            assert int(info[i]['scene'])==i
            m=[sum(design(v)[0] for k,v in g.items() if int(PLANS[u.index(k)][-1])==b) for b in [0,1]]
            assert 2*min(m)==recorded.get(i,0)
            assert all(info[i]['rgb_labels'][j]!=info[i]['rgb_labels'][k] for z,j,k in edges)
        target={r['metric']:r for r in read(folder/'switch.csv')}
        print('dual checks pass, fitting deletions',flush=True)
        for s in sorted(set(C)|{sg}):
            variants={}
            for i,m in recorded.items():
                E={}
                for key,(a,b) in panel[i].items():
                    z,j,k=key
                    def hit(j,k):
                        v={'+':1,'-':-1,'0':0}[s[j]]*(x[i,j]-x[i,k])
                        return F(1,2) if v==0 else F(int(v>0))
                    E[key]=((hit(j,k)+hit(k,j))/2,b)
                variants[i]=E
            d={r['metric']:r for r in fs.summarize(variants)}
            row=dict(panel=phase,sign=s,original=int(s==sg),deletions=C[s])
            for v in ('within','cross'):
                for h in ('low','high'):
                    row[v+'_'+h]=d[v+'_gap'][h]
                    if s==sg:assert row[v+'_'+h]==target['centroid_minus_B_'+v][h]
            print(row)
            result.append(row)
    write(out/'switch_deletion.csv',result)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'visual')
    main(p.parse_args().out)
