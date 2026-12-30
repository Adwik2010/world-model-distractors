"""NumPy replay of all four conditions. See PLAN.md."""
from itertools import combinations
from pathlib import Path
import argparse, csv, io

import numpy as np

HERE = Path(__file__).resolve().parent
LAST = [4 in pair for pair in combinations(range(5),2)]


def queries(row):
    rgb, t, g = [row[k+'_labels'] for k in ('rgb','T','agent')]

    def match(a,b,cross):
        return (rgb[a]!=rgb[b] and t[a]!=t[b] and
                (g[a]!=g[b])==cross and (LAST[a]!=LAST[b])==cross)

    for i,j in combinations([u for u in range(10) if not LAST[u]],2):
        if not match(i,j,False):
            continue
        for k,l in combinations([u for u in range(10) if LAST[u]],2):
            if match(k,l,False) and match(i,k,True) and match(j,l,True):
                return [(i,j,k),(j,i,l),(k,l,i),(l,k,j)]
    return []


def table(out, name, rows, write):
    sink = io.StringIO()
    writer = csv.DictWriter(sink, list(rows[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    path = out / name
    if write:
        path.write_bytes(sink.getvalue().encode())
    else:
        assert sink.getvalue()==path.read_text(), name


def run(out, root, write=False):
    with (root/'third/scenes.csv').open(newline='') as stream:
        scenes = list(csv.DictReader(stream))
    assert len(scenes)==128
    with np.load(out/'distances.npz',allow_pickle=False) as archive:
        data = dict(archive)
    with np.load(out/'images.npz',allow_pickle=False) as archive:
        rgb = archive['rgb']
    with np.load(root/'third/ordered_d.npz',allow_pickle=False) as archive:
        source = dict(archive)
    ids = data['ids']
    expected = [[s,q,m,x] for s,r in enumerate(scenes) for q,m,x in queries(r)]
    assert ids.tolist()==expected
    n = len(expected)
    assert n>0 and n%4==0
    assert rgb.shape==(n,5,224,224,3) and rgb.dtype==np.uint8
    names = ['MM','MX','XM','XX']
    for j in range(0,n,4):
        assert len(set(ids[j:j+4,0]))==1
        bank = {ids[k,1]:rgb[k,0] for k in range(j,j+4)}
        assert len(bank)==4
        for u in range(j,j+4):
            assert np.array_equal(bank[ids[u,2]],rgb[u,1])
            assert np.array_equal(bank[ids[u,3]],rgb[u,4])
            # Post hoc symmetry check. At the reversed quartet index
            # the M and X donors exchange places, so hybrids coincide.
            assert np.array_equal(rgb[u,2],rgb[j+3-(u-j),3])
    depth = data['depth']
    assert depth.shape==(n,4) and np.isfinite(depth).all()
    changed = np.any(rgb[:,1:]!=rgb[:,0,None],axis=-1).sum(axis=(-2,-1))
    bankrows = []
    for j,name in enumerate(names):
        d = depth[:,j]
        p = changed[:,j]
        row = dict(condition=name,queries=n,penetrations=int((d>0).sum()),
                   depth_median=round(float(np.median(d)),6),
                   depth_max=round(float(d.max()),6),
                   identical=int((p==0).sum()),pixels_min=int(p.min()),
                   pixels_median=float(np.median(p)),pixels_max=int(p.max()))
        print(row)
        bankrows.append(row)
    table(out, 'geometry.csv', bankrows, write)
    boot = np.random.default_rng(2026122925).integers(0,n//4,size=(20000,n//4))
    summary, differences = [], []
    for name in ('push','latent'):
        s,q,m,x = ids.T
        original = np.stack([source[name][s,q,i] for i in (q,m,x)],axis=1)
        d = data[name]
        assert d.shape==(n,5) and np.isfinite(d).all()
        maximum = float(np.abs(original - d[:,[0,1,4]]).max())
        print('Max distance difference from original panel', name, maximum)
        assert maximum < 1e-6
        assert np.array_equal(np.sign(original[:,1:]-original[:,:1]),
                             np.sign(d[:,[1,4]]-d[:,:1]))
        margins = d[:,1:]-d[:,:1]
        credit = (margins>0).astype(float)+.5*(margins==0)
        assert np.all(credit[changed==0]==.5)
        for j,cell in enumerate(names):
            row = dict(model=name,condition=cell,queries=n,
                       hits=float(credit[:,j].sum()),ties=int((margins[:,j]==0).sum()),
                       accuracy=round(float(credit[:,j].mean()),9),
                       max_original_error=f'{maximum:.10g}')
            print(row)
            summary.append(row)
        for a,b,component in [(0,1,'disk'),(2,3,'disk'),(0,2,'block'),
                              (1,3,'block'),(0,3,'both'),(1,2,'hybrid_swap')]:
            delta = credit[:,b]-credit[:,a]
            per_scene = delta.reshape(-1,4).mean(axis=1)
            lower,upper = np.percentile(per_scene[boot].mean(axis=1),[2.5,97.5])
            row = dict(model=name,component=component,start=names[a],end=names[b],
                       improved=int((delta>0).sum()),worsened=int((delta<0).sum()),
                       unchanged=int((delta==0).sum()),
                       gain_pp=round(float(delta.mean()*100),6),
                       lo95=round(float(lower*100),6),hi95=round(float(upper*100),6))
            print(row)
            differences.append(row)
    table(out,'scores.csv',summary,write)
    table(out,'changes.csv',differences,write)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',nargs='?',type=Path,default=HERE/'results')
    p.add_argument('--transfer',type=Path,default=HERE.parent)
    p.add_argument('--write',action='store_true')
    a = p.parse_args()
    if not __debug__:
        raise RuntimeError('Do not use -O')
    run(a.out,a.transfer,a.write)
