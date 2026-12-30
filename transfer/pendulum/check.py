"""Verify all CSV inputs and regenerate score tables. Standard library, Python 3.10+."""
import csv
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import product
from math import atan2, degrees, pi, radians, remainder, sin, tau
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RATES = range(-7,8,2)
PLANS = [''.join(p) for p in product('01', repeat=10) if p.count('1')==5]
VIEWS = ['constant','now_plan','history_count','history_moment','history_first5',
         'history_joint','history_plan']


def moment(p):
    return sum(i for i,b in enumerate(p,1) if b=='1')


def keys(j,p):
    return [(),p,j,(j,moment(p)),(j,p[:5]),(j,p[:5],moment(p)),(j,p)]


def sector(a,n=4,offset=0.):
    return int((a-offset)%tau/(tau/n))


def forward(j,p,g,hold):
    x,v = 0.,j/9
    touched = False
    for b in p:
        for _ in range(hold):
            v = max(-8,min(8,v+(.075*g*sin(x)+(.3 if b=='1' else -.3))))
            x += v/20
            touched |= abs(v)==8
    return x,touched


def read(name):
    with (ROOT/(name+'.csv')).open(newline='') as f:
        return list(csv.DictReader(f))


def save(name,header,rows):
    with (ROOT/(name+'.csv')).open('w',newline='') as f:
        w = csv.writer(f,lineterminator='\n')
        w.writerow(header)
        w.writerows(rows)


def verify(name,g,hold):
    js = {}
    for r in read('history'):
        # Infer the signed speed from two position observations alone.
        assert (float(r['cos']),float(r['sin']))==(1.,0.)
        prev = atan2(float(r['prev_sin']),float(r['prev_cos']))
        j = round(-180*prev)
        assert j==int(r['ninths']) and abs(j/9+20*prev)<1e-6
        js[j]=j
    assert sorted(js)==list(RATES)
    angles = {}
    touches, correct, free, err, margin = 0,0,0,0.,pi
    for r in read(name):
        j,p,a = int(r['ninths']),r['plan'],float(r['angle'])
        y = int(r['quadrant'])
        assert sector(a)==y and (j,p) not in angles
        angles[j,p] = a
        x,hit = forward(js[j],p,g,hold)
        # Sum of the linearly decaying torque weights for a balanced plan.
        z = hold*.5*j/9 - .015*hold**2*(2*moment(p)-55)
        if not g:
            assert abs(x-z)<1e-10 and not hit
        err = max(err,abs(remainder(a-x,tau)))
        margin = min(margin,abs(remainder(a,pi/2)))
        touches += hit
        correct += sector(x)==y
        free += sector(z)==y
    assert set(angles)==set(product(RATES,PLANS)) and err<1e-6
    assert correct==len(angles) and margin>err
    for (j,p),a in angles.items():
        comp = ''.join('1' if b=='0' else '0' for b in p)
        assert abs(a+angles[-j,comp])<1e-6
    print(name, 'speed limit', touches, 'correct',correct,'linear',free,'min margin deg',degrees(margin))
    return angles,[name,touches,correct,free,err,degrees(margin)]


def scores(angles,n=4,offset=0.,tilt=False,resolution=0):
    cells = [defaultdict(Counter) for _ in VIEWS]
    total = 0
    for (j,p),a in angles.items():
        w = 3 if tilt and j>0 else 1
        total += w
        answer = sector(a,n,offset) if n else a%tau
        hs = round(degrees(-j/180)/resolution) if resolution else j
        for table,key in zip(cells,keys(hs,p)):
            table[key][answer]+=w
    def best(c):
        if n:
            return max(c.values())
        # Slide a 30-degree closed arc until its left endpoint meets a target.
        pts = sorted(c.elements())
        ext = pts+[x+tau for x in pts]
        return max(bisect_right(ext,a+pi/6)-i for i,a in enumerate(pts))
    return [total]+[sum(best(c) for c in t.values()) for t in cells]


def pairs(angles,g,hold):
    # Independently enumerate collisions via suffix count and local time sum.
    groups=defaultdict(list)
    for p in PLANS:
        groups[p[:5],p[5:].count('1'),moment(p[5:])].append(p)
    assert Counter(map(len,groups.values()))=={1:132,2:60}
    out = []
    for group in groups.values():
        if len(group)==1:
            continue
        p,q = group
        assert keys(0,p)[5]==keys(0,q)[5]
        diff, robust, widths, interior, interior_diff = 0,0,[],0,0
        for j in RATES:
            a,b=angles[j,p],angles[j,q]
            widths.append(degrees(abs(remainder(a-b,tau))))
            conflict = sector(a)!=sector(b)
            diff += conflict
            if not any(forward(j,plan,g,hold)[1] for plan in (p,q)):
                interior += 1
                interior_diff += conflict
            robust += conflict and min(abs(remainder(x,pi/2)) for x in (a,b))>radians(5)
        out.append((p,q,moment(p),diff,robust,min(widths),interior,interior_diff))
    assert sum(row[3] for row in out)==len(angles)-scores(angles)[-2]
    assert sum(degrees(abs(remainder(angles[j,p]-angles[j,q],tau)))>30
               for p,q,*_ in out for j in RATES)==len(angles)-scores(angles,0)[-2]
    return out


def main():
    if not __debug__:
        raise RuntimeError('Assertions required. Use python -B check.py')
    stats, summary, collisions, margins = [],[],[],[]
    sensors=[]
    for name,g,h in [('native',10,4),('native1',10,1),('native2',10,2),('zero',0,4)]:
        data,row=verify(name,g,h)
        stats.append(row)
        groups=pairs(data,g,h)
        print('joint disagreements, robust, neither at speed limit, disagreements there',
              [sum(c[i] for c in groups) for i in (3,4,6,7)])
        collisions.extend([[name,*c] for c in groups])
        sets=[('uniform',data,False)]
        if name=='native':
            hard={p for c in groups if c[3]==8 for p in c[:2]}
            assert len(hard)==4
            sets.extend([('positive_75pct',data,True),
                         ('selected_four',{k:a for k,a in data.items() if k[1] in hard},False)])
        for law,d,tilt in sets:
            for n,o in [(4,0),(2,0),(8,0),(4,45),(0,0)]:
                summary.append([name,law,n or 'within15deg',o,*scores(d,n,radians(o),tilt)])
            if not tilt:
                margins.append([name,law,len(d),*[sum(abs(remainder(a,pi/2))<=radians(t)
                           for a in d.values()) for t in (0.01,1,5)]])
                if name=='native':
                    for res in (.5,1,2,5):
                        codes = {round(degrees(-j/180)/res) for j in RATES}
                        vals = scores(d,resolution=res)
                        if len(codes)==1:
                            assert vals[-1]==vals[2]
                        sensors.append([law,res,len(codes),*vals])
    # Regression checks for the primary tables, after computing all quantities.
    expected = {
        ('native','uniform'):[2016,596,1040,642,818,1208,1772,2016],
        ('native','selected_four'):[32,10,12,14,16,16,16,32],
        ('native1','uniform'):[2016,1008,1274,1750,1968,1948,2014,2016],
        ('native2','uniform'):[2016,729,982,942,1246,1790,2002,2016],
        ('zero','uniform'):[2016,538,948,584,2016,1192,2016,2016],
    }
    results = {(r[0],r[1]):r[4:] for r in summary if r[2:4]==[4,0]}
    for key,values in expected.items():
        assert results[key]==values
    save('scores',['system','law','sectors','rotation_deg','mass',*VIEWS],summary)
    save('pairs',['system','p','q','moment','different','safe5','min_sep_deg',
                  'neither_at_cap','different_neither_at_cap'],collisions)
    save('physics',['system','hit_cap','rollout_correct','gravity_free_correct',
                    'max_rollout_error_rad','min_boundary_deg'],stats)
    save('margins',['system','law','mass','within_0.01deg','within_1deg','within_5deg'],margins)
    save('sensor',['law','deg','prior_codes','mass',*VIEWS],sensors)


if __name__=='__main__':
    main()
