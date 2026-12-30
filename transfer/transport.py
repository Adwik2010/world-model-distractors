"""Analyse PushT fixed empirical panels. All searches are finite label-conditioned sensitivity checks."""
import argparse,itertools,csv,json
from fractions import Fraction as F
from pathlib import Path
from collections import Counter,defaultdict
import fairrank as fr
ROOT=Path(__file__).resolve().parent
PLANS=[''.join('1' if k in pair else '0' for k in range(5)) for pair in itertools.combinations(range(5),2)]
def read(path):
    with path.open(newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
def load(split):
    if split=='pilot':return sum((read(ROOT/'development'/f'{m}_cpu.csv') for m in ('push','latent')),[])
    return read(ROOT/'confirmed'/'confirm.csv')
def make(rows,n):
    result=[]
    for i in range(n):
        D={r['model']:r for r in rows if r['mode']=='ordered' and r['arm']=='timing' and int(r['scene'])==i}
        a,b=D['push'],D['latent']
        assert a['labels']==b['labels'] and len(a['labels'])==10
        for p,t,u,v in zip(PLANS,a['labels'],a['answers'],b['answers'],strict=True):
            result.append(dict(scene=str(i),plan=p,label=t,a=int(t==u),b=int(t==v)))
    return result
def ceiling(data,x):
    sums=defaultdict(Counter)
    for w,(i,p,t,a,b) in zip(x,data,strict=True):sums[i][t]+=w
    return sum(max(c.values()) for c in sums.values())/len(x)
def run(folder,verify):
    folder.mkdir(exist_ok=True,parents=True)
    output=[]
    for split,n in [('pilot',24),('confirmation',128)]:
        rows=make(load(split),n)
        data=fr.panel(rows)
        path=folder/(split+'.csv')
        if verify:assert fr.panel(read(path))==data
        else:write(path,rows)
        base=ceiling(data,[F(1)]*len(data))
        for match in ['none','slots','outcome','both']:
            for limits,box in [('free',(0,10)),('bounded',('1/2','2')),('narrow',('2/3','4/3'))]:
                filename=folder/(split+'_'+match+'_'+limits+'.json')
                if verify:proof=json.loads(filename.read_text())
                else:
                    proof=fr.solve(data,match,box)
                    filename.write_text(json.dumps(proof,separators=(',',':')))
                assert proof['match']==match and list(map(F,box))==list(map(F,proof['box']))
                lo,hi=fr.check(data,proof)
                x=list(map(F,proof['max']['x']))
                a=sum(w*r[-2] for w,r in zip(x,data))/len(data)
                b=sum(w*r[-1] for w,r in zip(x,data))/len(data)
                tv=sum(abs(w-1) for w in x)/(2*len(data))
                top=ceiling(data,x)
                if match in ('outcome','both'):assert top==base
                assert a-b==hi
                row=dict(split=split,match=match,box=limits,uniform=sum(u-v for i,p,t,u,v in data)/len(data),
                         low=lo,high=hi,at_max_a=a,at_max_b=b,at_max_tv=tv,uniform_ceiling=base,at_max_ceiling=top)
                output.append(row)
                print(split,match,limits,*[round(100*float(v),3) for v in list(row.values())[3:]])
    report=folder/'intervals.csv'
    if verify:assert read(report)==[{k:str(v) for k,v in r.items()} for r in output]
    else:write(report,output)
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=ROOT/'couplings')
    p.add_argument('--verify',action='store_true')
    args=p.parse_args()
    run(args.out,args.verify)
