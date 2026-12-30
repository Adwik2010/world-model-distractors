"""Third panel. Run from transfer. Use a new directory for generation."""
from pathlib import Path
from fractions import Fraction as F
from itertools import combinations
import argparse, hashlib, json, sys
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))
from transport import PLANS, read, write
from visualprobe import extract, pilot
from utility import fixed_switch as fs

def lock():
    files = ['third/PLAN.md', 'third/run.py', 'ablation/components.py',
             'visualprobe.py', 'transport.py', 'utility/fixed_switch.py',
             'arena/scenes.npz', 'LOCK.json', 'replication/scenes.csv',
             'confirmed/scene_hashes.csv']
    return {f: hashlib.sha256((ROOT/f).read_bytes()).hexdigest() for f in files}

def generate(weights, out):
    import torch, confirm
    from ablation.components import sample, classes
    confirm.frozen_check()
    torch.set_num_threads(4)
    nets = {m: confirm.WM(weights, m) for m in ['push', 'latent']}
    ds = {mode: {m: [] for m in nets} for mode in ['ordered','pooled']}
    batch, meta, features = [], [], []
    used = {r['digest'] for f in ('confirmed/scene_hashes.csv', 'replication/scenes.csv')
            for r in read(ROOT/f)}
    for i, params in enumerate(confirm.designs(n=128, seed=2026122917)):
        data, _, parts = sample(*params)
        digest = hashlib.sha256(b''.join(x.tobytes() for x in data)).hexdigest()
        assert digest not in used
        used.add(digest)
        x,h,a,y,l,c,state = data
        features.append(extract(x[0],a[0],y))
        def digits(z):
            return ''.join(map(str,z))
        meta.append(dict(scene=i,digest=digest,rgb_labels=digits(l[0]),
                    T_labels=digits(classes(parts['T'])),
                    agent_labels=digits(classes(parts['agent'])),contact=int((c>0).sum())))
        batch.append(data)
        if len(batch)<8:
            continue
        x,h,a,y,l = confirm.batch(batch)[:5]
        imgs = np.concatenate([x.reshape(-1,224,224,3), y.reshape(-1,224,224,3)])
        for m,net in nets.items():
            pred,tgt = confirm.evaluate(net,confirm.encode(net,imgs,8).numpy(),h,a,l)
            for k in range(8):
                t = tgt[k,0,l[k,0]].astype(float)
                for mode in ds:
                    v = pred[mode][k,0].astype(float)
                    ds[mode][m].append(((v[:,None]-t[None])**2).mean(-1))
        batch = []
        print('processed',i+1,flush=True)
    assert len(meta)==128 and not batch
    write(out/'scenes.csv',meta)
    np.save(out/'features.npy',np.stack(features))
    for mode, matrices in ds.items():
        np.savez_compressed(out/(mode+'_d.npz'),**{m:np.stack(c) for m,c in matrices.items()})

def preference(plan, r, proj, counts, sign, distances):
    # No scene, display identity, competing plan or ground truth is passed.
    idle = plan[-1]=='0'
    def vote(delta):
        return F(int(delta>0)*2+int(delta==0),2)
    def pick(delta, farther):
        return vote(delta if farther else -delta)
    gap = r[0]-r[1]
    result = dict(last=pick(gap,idle),
                  flags=pick(gap,idle if abs(gap)>1 else plan[-2:]=='11'),
                  centroid=vote(sign*(proj[0]-proj[1])),
                  frequency=pick(counts[0]-counts[1],idle))
    for m, values in distances.items():
        result[m] = sum(vote(b-a) for a,b in values)/len(values)
    return result

def analyse(out):
    panel = fs.pusht(out/'scenes.csv',out/'ordered_d.npz')
    rows = read(out/'scenes.csv')
    assert len(rows)==128
    feat = np.load(out/'features.npy')
    ds, pooled = (dict(np.load(out/(k+'_d.npz'))) for k in ('ordered','pooled'))
    sign = np.sign(pilot()[:,1])
    rng = np.random.default_rng(241905)
    tables, checks, bank = {}, [], []
    for s, edges in panel.items():
        labels = rows[s]['rgb_labels']
        for label in sorted(set(labels)):
            bank.append(dict(scene=s,representative=labels.index(label),count=labels.count(label),
                             prior=str(F(labels.count(label),10))))
        for e, ref in edges.items():
            kind,i,j = e
            order = rng.permutation([i,j]).tolist()
            ids = [labels.index(labels[q]) for q in order]
            assert len(set(ids))==2
            r = np.linalg.norm(feat[s,ids,1:3],axis=1)
            proj = feat[s,ids,1]
            counts = [labels.count(labels[q]) for q in ids]
            scores = []
            for u in order:
                legal = [v for v in range(10) if PLANS[v][-1]==PLANS[u][-1]]
                d = {}
                for tag,m in zip('AB',['push','latent']):
                    d[tag] = ds[m][s,[u]][:,ids]
                    d[tag+'_perm'] = ds[m][s,legal][:,ids]
                    d[tag+'_mean'] = pooled[m][s,[u]][:,ids]
                def offered(c, reverse=False):
                    k = slice(None,None,-1 if reverse else 1)
                    return preference(PLANS[u],r[k],proj[k],c[k],sign[u],
                                      {m:x[:,k] for m,x in d.items()})
                hidden = offered([1,1])
                visible = offered(counts)
                assert offered(counts,True)=={k:1-v for k,v in visible.items()}
                assert hidden['frequency']==F(1,2)
                visible['blind'] = hidden['frequency']
                assert all(hidden[k]==visible[k] for k in hidden if k!='frequency')
                scores.append(visible)
            # Same display, swapped correct labels, now average over the two queries.
            means = {k:(scores[0][k]+1-scores[1][k])/2 for k in scores[0]}
            assert (means['A'], means['B'])==ref
            if kind=='M':
                for k in ['last','frequency','A_perm','B_perm']:
                    assert means[k]==F(1,2)
                if PLANS[i][-2:]==PLANS[j][-2:]:
                    assert means['flags']==F(1,2)
            checks.append(dict(scene=s,test=kind,i=i,j=j,left=order[0],**means))
            for k,v in means.items():
                paired = means.get(k[0]) if k.endswith(('_perm','_mean')) else means['flags']
                tables.setdefault(k,{}).setdefault(s,{})[e] = (v,paired)
    report = []
    for k,t in tables.items():
        for row in fs.summarize(t):
            if row['metric'] in ('A_within','A_cross','A_gain','within_gap','cross_gap'):
                report.append(dict(rule=k,other=k[0] if '_' in k else 'flags',**row))
    return {'results.csv':report,'pairs.csv':checks,'bank.csv':bank}

if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--generate',type=Path,help='directory of weights')
    p.add_argument('--out',type=Path,default=HERE)
    a = p.parse_args()
    assert lock()==json.loads((HERE/'lock.json').read_text())
    if a.generate:
        a.out.mkdir(exist_ok=False)
        generate(a.generate,a.out)
    for name, rows in analyse(a.out).items():
        if a.generate:
            write(a.out/name,rows)
        else:
            assert read(a.out/name)==[{k:str(v) for k,v in r.items()} for r in rows],name
    print('Verified third panel.')
