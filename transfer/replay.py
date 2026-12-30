"""Offline high-level checks, no network, writes only to temporary directories."""
from pathlib import Path
import subprocess,sys,tempfile
from transport import ROOT,read
def verify(*args):
    task=[sys.executable,'-B',*map(str,args)]
    print('Checking',args[0],flush=True)
    subprocess.run(task,cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
if __name__=='__main__':
    if not __debug__:raise RuntimeError('assertions must be enabled')
    with tempfile.TemporaryDirectory() as temp:
        d=Path(temp)
        verify('checks.py')
        verify('utility/test_fixed_switch.py')
        verify('audit_switch.py','--out',temp)
        verify('robust.py','--out',temp)
        import shutil
        for p in ('features.npy','separations.csv'):shutil.copyfile(ROOT/'visual'/p,d/p)
        verify('visualprobe.py','--out',d)
        for name in ('switch_deletion.csv','deletion.csv','strength.csv','controls.csv'):
            assert read(d/name)==read(ROOT/'visual'/name),name
        for script in ['bitcontrol.py','scales.py','radial.py']:
            verify(script,'--out',d)
        for name in ['radial_switch.csv','radial_ranges.csv','views32.csv','strict.csv','bit.csv','delete_scene.csv','scales.csv']:
            ref='replication' if name=='scales.csv' else 'visual'
            assert read(d/name)==read(ROOT/ref/name),name
        verify('tradeoff.py','--out',d)
        for name in ['first_two.csv','second_two.csv','tradeoff.csv']:
            assert read(d/name)==read(ROOT/'visual'/name),name
        verify('utility/frontier.py','visual/first_two.csv','--mass','100')
        print('Verified primary, pairing, exposure switches, both panels, controls, pilot deletions and auxiliary certificates.')
