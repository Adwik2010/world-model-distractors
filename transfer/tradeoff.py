"""Compute unrestricted pairing frontiers. No model scores are used."""
from utility import frontier
from transport import ROOT,PLANS,read,write
from fractions import Fraction as F
from pathlib import Path
import argparse
def run(out):
    result=[]
    for panel,folder in [('first','ablation/results'),('second','replication')]:
        H=read(ROOT/folder/'scenes.csv')
        for width in [1,2,3,4,5,0]:
            rows=[dict(scene=r['scene'],id=p,image=r['rgb_labels'][i],group=r['agent_labels'][i],
                  target=r['T_labels'][i],bit=p[-1],view=p[-width:] if width else str(int(p=='00011')))
                  for r in H for i,p in enumerate(PLANS)]
            if width==2:write(out/(panel+'_two.csv'),rows)
            pts=frontier.curve(rows)
            k=max(x for x,y in pts if x==y)
            print(panel,width,pts,k,frontier.accuracy(pts,pts[-1][0]))
            result.extend(dict(panel=panel,flags=width,**p) for p in frontier.emit(pts))
            if width in [0,2]:assert k==(50 if panel=='first' else 60)
    write(out/'tradeoff.csv',result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=ROOT/'visual')
    run(p.parse_args().out)
