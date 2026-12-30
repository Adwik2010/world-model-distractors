"""Offline artifact replay. No weights, network, model inference or tests on new data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import os
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
T=ROOT/'transfer'

def run(*args,cwd=T):
    print('Checking',args[0],flush=True)
    subprocess.run([sys.executable,'-B',*args],check=True,cwd=cwd)

def read(path):
    with path.open(newline='') as f:
        return list(csv.DictReader(f))

def main():
    if not __debug__:
        raise RuntimeError('Use Python without -O')
    os.environ.update(OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
    run('extra_checks.py',cwd=ROOT)
    for path in ('uncertainty/example.py','third/run.py','uncertainty/audit.py',
                 'overlap/replay.py','factorial/replay.py','exposure.py','replay.py','direct.py','continuous/verify.py'):
        run(path)
    with TemporaryDirectory() as temp:
        d=Path(temp)
        shutil.copytree(T/'pendulum',d/'pendulum')
        run('check.py',cwd=d/'pendulum')
        for path in (T/'pendulum').glob('*.csv'):
            assert read(path)==read(d/'pendulum'/path.name),path
    # Both models flip on the illustrated query, with the other two
    # schedules completing a feasible matched/crossed four-query design.
    import numpy as np
    sys.path.insert(0,str(T))
    from utility import fixed_switch as fs
    panel=fs.pusht(T/'ablation/results/scenes.csv',T/'ordered_d.npz')
    assert {('M',3,9),('M',0,1),('X',0,9),('X',1,3)}<=panel[4].keys()
    with np.load(T/'ordered_d.npz') as ds:
        for d in ds.values():
            assert d[4,9,3] < d[4,9,9] < d[4,9,0]
    pairs={(int(r['scene']),int(r['j']),int(r['k'])):int(r['pixels'])
           for r in read(T/'visual/separations.csv')}
    assert (pairs[4,3,9],pairs[4,0,9])==(277,804)
    with np.load(T/'factorial/results/distances.npz') as bank:
        feasible=bank['depth'][:,:2].max(1)<=0
        assert feasible.sum()==108
        for key,expected in [('push',[58,74]),('latent',[51,95])]:
            values=bank[key][feasible]
            assert (values[:,:1]<values[:,1:3]).sum(0).tolist()==expected
    print('Offline checks passed. Model and simulator reruns are separate.')

if __name__=='__main__':
    main()
