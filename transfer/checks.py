"""Fast offline evidence replay. Python 3.12 and NumPy. No weight or network access."""
import math,tempfile,subprocess,hashlib,sys,os,json,csv,itertools
from pathlib import Path
from fractions import Fraction as F
import numpy as np
from collections import Counter,defaultdict
from transport import read,ROOT,write,load
from matchtest import design,envelope
def children(args,folder=ROOT):
    subprocess.run([sys.executable,'-B',*map(str,args)],cwd=folder,check=True,stdout=subprocess.DEVNULL)
def compare(folder,reference):
    for p in folder.glob('*.csv'):
        assert read(p)==read(reference/p.name),p
def lock():
    for k,v in json.loads((ROOT/'LOCK.json').read_text()).items():
        assert hashlib.sha256((ROOT/k).read_bytes()).hexdigest()==v,k
    assert len({q['digest'] for q in read(ROOT/'confirmed'/'scene_hashes.csv')})==128
    rows=load('confirmation')
    golden=json.loads((ROOT/'confirmed'/'primary.json').read_text())
    for key,r in golden.items():
        def get(mode):
            group=sorted([a for a in rows if a['model']==key and a['mode']==mode],key=lambda a:int(a['scene']))
            assert [int(a['scene']) for a in group]==list(range(128))
            return np.array([sum(v==w for v,w in zip(a['labels'],a['answers'],strict=True)) for a in group])
        X,Y=get('ordered'),get('pooled')
        assert sum(X)==r['hits'] and sum(Y)==r['pooled_hits']
        D=(X-Y)/10
        assert abs(np.mean(D)-r['mean_gain'])<1.e-12
        assert list(map(int,[sum(D>0),sum(D==0),sum(D<0)]))==[r['wins'],r['ties'],r['losses']]
        for d,m in zip([D,-D],[r['paired_975'][0],-r['paired_975'][1]]):
            z=sum(math.prod(1+t*(x-m)/(1+m) for x in d) for t in (.25,.5,.75,1.))/4
            assert abs(z-80)<1e-8
        assert min(r['paired_975'])>0
    print('Primary, both intervals and protocol digests verified')
def two():
    rows=read(ROOT/'development'/'room.csv')
    timed=json.loads((ROOT.parent/'bench'/'data'/'timing5.json').read_text())
    obs=defaultdict(F);cap=defaultdict(F);seen=set()
    for r in rows:
        mode,view,p=r['scheme'],r['view'],r['plan']
        k=(r['norm'],mode,view)
        assert (k,p,r['scene']) not in seen
        seen.add((k,p,r['scene']))
        s=F(timed[p]) if mode=='timing' else F(1,6) if mode=='instant' else F(1)
        w=[F(x,36) for x in ([6]*5+[1]*6)] if mode!='instant' else [F(1)]+[F()]*10
        g=defaultdict(Counter);hits=F()
        for d,(m,a) in enumerate(zip(w,r['prediction'],strict=True)):
            label=p[:max(0,5-d)].count('1')
            hits+=m*(label==int(a))
            g[max(0,d-5) if view=='suffix' else 0][label]+=m
        assert abs(float(hits)-float(r['weighted_hit']))<1e-9
        obs[k]+=s*hits/300
        cap[k]+=s*sum(max(c.values()) for c in g.values())/300
    assert len(rows)==9600
    print('TwoRoom',[(k,str(v),str(cap[k])) for k,v in obs.items()])
def test_dp():
    # Independent exhaustive permutations for small random fixtures.
    rng=np.random.default_rng(62)
    for n in range(1,8):
        for _ in range(8):
            y=list(rng.integers(0,4,n));d={(i,j):(int(rng.integers(-5,6)),) for i,j in itertools.combinations(range(n),2) if y[i]!=y[j]}
            if not d:assert design(y)[0]==0;continue
            a=[]
            for pi in itertools.permutations(range(n)):
                S=[(min(i,j),max(i,j)) for i,j in enumerate(pi) if i!=j]
                if all(z in d for z in S):a.append((len(S),sum(d[z][0] for z in S)))
            n0=max(a)[0];v=[z for m,z in a if m==n0]
            assert envelope(y,d)==(n0,(min(v),),(max(v),))
    print('Small pairing checks passed')
if __name__=='__main__':
    if not __debug__:raise RuntimeError('enable assertions')
    lock();two();test_dp()
    with tempfile.TemporaryDirectory() as tmp:
        t=Path(tmp)
        children(['views.py','--out',t/'summaries']);compare(t/'summaries',ROOT/'summaries')
        children(['balance.py','--out',t/'balanced']);compare(t/'balanced',ROOT/'balanced')
        for name in ('transport','breakpoint'):children([name+'.py','--verify'])
        children(['moments.py',t]);compare(t,ROOT)
        for name in ('verify','distance'):children([name+'.py'],ROOT/'continuous')
        print('Balanced scores, view comparisons, all coupling certificates and pendulum laws verified')
