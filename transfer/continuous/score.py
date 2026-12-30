"""Re-score stored endpoints with NumPy only. No network or mutable randomness."""
from collections import Counter, defaultdict
from itertools import combinations
import argparse
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ('naive','geometric','unstructured','structured')
WIDTH = np.pi/2
# Optimal joint-summary pair and its complement, chosen by the companion on Gym labels.
CHALLENGE = {'0011001101','0011010011','1100101100','1100110010'}


def read(path):
    with path.open() as f:
        data = list(csv.DictReader(f))
    assert len(data)==6208
    assert len(set((x['hold'],x['ninths'],x['plan']) for x in data))==len(data)
    return data


def save(path,rows):
    with path.open('w',newline='') as f:
        table = csv.DictWriter(f,fieldnames=rows[0].keys(),lineterminator='\n')
        table.writeheader()
        table.writerows(rows)


def schemes(rows):
    plans = np.array([r['plan'] for r in rows])
    constant = np.array([p.startswith('u') for p in plans])
    n_switch = np.array([sum(i!=j for i,j in zip(p,p[1:])) for p in plans])
    parts = {'constant5':constant,'constant2':np.isin(plans,['u-2','u+2'])}
    if not constant.all():
        parts.update(balanced=~constant,few=(~constant)&(n_switch<=4),
                     many=(~constant)&(n_switch>=5),challenge=np.isin(plans,list(CHALLENGE)))
        assert sum(parts['challenge'])==32 and sum(~constant)==2016
    return parts


def sectors(x,n=4,shift=0.):
    return np.floor(((x-shift)%(2*np.pi))/(2*np.pi/n)).astype(int)%n


def absdiff(x,y):
    return np.abs(np.arctan2(np.sin(x-y),np.cos(x-y)))


def upper(rows,labels):
    modes = defaultdict(lambda:defaultdict(Counter))
    for row,k in zip(rows,labels):
        p,j = row['plan'],row['ninths']
        if p.startswith('u'):
            seq = (int(p[1:]),)*10
        else:
            seq = tuple(4*int(i)-2 for i in p)
        total = sum(seq)
        moment = sum(t*u for t,u in enumerate(seq,1))
        for tag,key in [('current_plan',p),('state_count',(j,total)),
                        ('state_moment',(j,total,moment)),('state_prefix',(j,seq[:5])),
                        ('state_joint',(j,total,moment,seq[:5]))]:
            modes[tag][key][int(k)] += 1
    return {tag:sum(max(c.values()) for c in g.values()) for tag,g in modes.items()}


def metrics(x,y):
    d = absdiff(x,y)
    def hits(n,shift=0.):
        return np.count_nonzero(sectors(x,n,shift)==sectors(y,n,shift))
    return dict(quadrant=hits(4),tol15=np.count_nonzero(d<=np.pi/12),
                mae_deg=round(float(np.degrees(d).mean()),8),
                rotation_mean=round(float(np.maximum(1-d/WIDTH,0).mean()),10),
                half=hits(2),octant=hits(8),shift45=hits(4,np.pi/4))


def sweep(y,xs,parts):
    # On an open rotation interval the indicator is constant. Increasing the
    # origin past the preceding endpoint breaks agreement and passing the
    # following one restores it, for shortest arcs shorter than a quadrant.
    points = np.unique(np.concatenate(([0.,WIDTH],*(x%WIDTH for x in [y,*xs]))))
    mass = np.diff(points)/WIDTH
    starts = points[:-1]
    # Anchor immediately before 0, when exact multiples still belong to
    # the sector beginning there. Process zero events for the first interval.
    ans = {}
    for name,mask in parts.items():
        counts = []
        for x in xs:
            event = np.zeros(len(starts),dtype=int)
            delta = np.arctan2(np.sin(x-y),np.cos(x-y))
            ok = mask & (abs(delta)<WIDTH)
            sign = np.sign(delta[ok]).astype(int)
            one = np.searchsorted(starts,y[ok]%WIDTH)
            two = np.searchsorted(starts,x[ok]%WIDTH)
            np.add.at(event,one,-sign)
            np.add.at(event,two,+sign)
            initial = np.count_nonzero(sectors(x[mask])==sectors(y[mask]))
            values = initial+event.cumsum()
            expected = np.maximum(1-abs(delta[mask])/WIDTH,0).sum()
            assert abs(np.dot(values,mass)-expected)<1e-7
            counts.append(values)
        ans[name] = np.stack(counts)
    return mass,ans


def rankings(meta,y,xs,parts):
    mass,scores = sweep(y,xs,parts)
    for i,j in combinations(range(len(MODELS)),2):
        def compare(a,b=None):
            first = np.sign(scores[a][i]-scores[a][j])
            second = np.sign(scores[b][i]-scores[b][j]) if b else first
            result = {**meta,'left':MODELS[i],'right':MODELS[j],'law_a':a,'law_b':b or a}
            for v,label in [(1,'L'),(0,'T'),(-1,'R')]:
                for w,other in [(1,'L'),(0,'T'),(-1,'R')]:
                    result[label+other] = round(float(mass[(first==v)&(second==w)].sum()),10)
            return result
        for name in parts:
            yield compare(name)
        for a,b in [('constant5','balanced'),('constant2','balanced'),('few','many'),
                    ('balanced','challenge')]:
            if b in parts:
                yield compare(a,b)


def score(input_file,directory):
    rows = read(input_file)
    results, ceilings, diagnostics, rotations = [],[],[],[]
    for hold in [0,1,2,4]:
        examples = [r for r in rows if int(r['hold'])==hold]
        arr = {k:np.array([float(r[k]) for r in examples]) for k in examples[0] if k!='plan'}
        parts = schemes(examples)
        for target in ['source','gym']:
            y = arr[target]
            rotations.extend(rankings(dict(hold=hold,target=target),y,[arr[k] for k in MODELS],parts))
            for law,mask in parts.items():
                sub = [r for r,m in zip(examples,mask) if m]
                base = dict(hold=hold,target=target,law=law,n=len(sub))
                ceilings.append({**base,**upper(sub,sectors(y[mask]))})
                for name in (*MODELS,'source','unbounded','gym','fine'):
                    results.append({**base,'predictor':name,**metrics(arr[name][mask],y[mask])})
        for law,mask in parts.items():
            diag = dict(hold=hold,law=law,n=int(mask.sum()),touched=int(arr['clipped'][mask].sum()))
            for a,b in [('source','fine'),('source','gym'),('source','unbounded'),('unbounded','gym')]:
                x,y = arr[a][mask],arr[b][mask]
                diag[a+'_'+b+'_changes'] = np.count_nonzero(sectors(x)!=sectors(y))
                diag[a+'_'+b+'_max_rad'] = float(absdiff(x,y).max())
            for name in MODELS:
                diag[name+'_radius_min'] = float(arr[name+'_radius'][mask].min())
                diag[name+'_radius_max'] = float(arr[name+'_radius'][mask].max())
            diagnostics.append(diag)
    directory.mkdir(exist_ok=True,parents=True)
    for key,sheet in [('scores',results),('bounds',ceilings),('checks',diagnostics),('rotations',rotations)]:
        save(directory/(key+'.csv'),sheet)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=ROOT/'endpoints.csv')
    parser.add_argument('--out',type=Path,default=ROOT)
    args = parser.parse_args()
    score(args.input,args.out)
