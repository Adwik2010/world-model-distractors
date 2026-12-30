"""Exploratory law sensitivity after main inspection. Uses stored results only."""
import argparse
from pathlib import Path
from collections import defaultdict
from itertools import combinations

import numpy as np
from score import ROOT, MODELS, WIDTH, read, sectors, absdiff, save, sweep


def envelope(delta,keys):
    """Sharp range and TV to tie when each group keeps its pooled probability."""
    groups = defaultdict(list)
    for key,x in zip(keys,delta):
        groups[key].append(x)
    orient = 1 if sum(delta)>=0 else -1
    budget, left = 0.,abs(sum(delta))
    drops = [orient*x-min(orient*t for t in v) for v in groups.values() for x in v]
    for gain in sorted(drops,reverse=True):
        if left<=1e-12 or gain<=0:
            break
        budget += min(1.,left/gain)
        left -= gain
    return dict(cells=len(groups),mean=float(np.mean(delta)),
                minimum=sum(len(v)*min(v) for v in groups.values())/len(keys),
                maximum=sum(len(v)*max(v) for v in groups.values())/len(keys),
                tv_to_tie=budget/len(keys) if left<=1e-12 else '')


def evaluate(input_file,directory):
    data = read(input_file)
    records,examples = [],[]
    for hold in (1,2,4):
        subset = [r for r in data if int(r['hold'])==hold and not r['plan'].startswith('u')]
        lookup = {(r['plan'],int(r['ninths'])):r for r in subset}
        plans = sorted(set(p for p,j in lookup if p.startswith('0')))
        assert len(plans)==126
        comp = lambda p: ''.join('01'[1-int(b)] for b in p)
        cells = {'all': [],'count':[],'prefix':[],'moment':[],'joint':[]}
        for p in plans:
            moment = sum(i for i,c in enumerate(p,1) if c=='1')
            assert p.count('1')==5
            cells['count'].append(0)
            cells['prefix'].append(p[:5])
            cells['moment'].append(min(moment,55-moment))
            cells['joint'].append((p[:5],moment))
            cells['all'].append(p)
        arr = {k:np.array([[float(lookup[q,j][k]) for q in (p,comp(p))
                             for j in range(-7,8,2)] for p in plans])
               for k in ['source','gym',*MODELS]}
        for target in ('source','gym'):
            y = arr[target]
            per = {}
            wins = defaultdict(list)
            for n,p in enumerate(plans):
                mass,series = sweep(y[n],[arr[k][n] for k in MODELS],{'c':np.ones(16,bool)})
                for i,j in combinations(range(4),2):
                    a,b = series['c'][[i,j]]
                    wins[i,j].append([float(sum(mass[a>b])),float(sum(mass[a<b]))])
            for k in MODELS:
                x = arr[k]
                e = absdiff(x,y)
                per[k] = dict(quadrant=(sectors(x)==sectors(y)).mean(axis=1),
                              tol15=(e<=np.pi/12).mean(axis=1),
                              rotation_mean=np.maximum(1-e/WIDTH,0).mean(axis=1),
                              neg_mae_deg=-np.degrees(e).mean(axis=1))
            for i,j in combinations(range(4),2):
                a,b = MODELS[i],MODELS[j]
                base = dict(hold=hold,target=target,left=a,right=b)
                for metric,values in per[a].items():
                    delta = values-per[b][metric]
                    for rule,keys in cells.items():
                        records.append({**base,'metric':metric,'preserve':rule,
                                        **envelope(delta,keys)})
                for n,p in enumerate(plans):
                    lwin,rwin = wins[i,j][n]
                    examples.append({**base,'plan':p,'complement':comp(p),
                                     **{k:per[a][k][n]-per[b][k][n] for k in per[a]},
                                     'left_rotation_win':lwin,'right_rotation_win':rwin})
    directory.mkdir(exist_ok=True,parents=True)
    save(directory/'envelopes.csv',records)
    save(directory/'complements.csv',examples)


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input',type=Path,default=ROOT/'endpoints.csv')
    parser.add_argument('--out',type=Path,default=ROOT)
    args = parser.parse_args()
    evaluate(args.input,args.out)

