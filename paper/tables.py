"""Rebuild the two main tables and coverage plot from verified results."""
import csv
from fractions import Fraction as F
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
T=HERE.parent/'transfer'
def rows(name):
    with (T/name).open(newline='') as stream:
        return list(csv.DictReader(stream))

def pc(v):
    return f'{float(F(v)*100):.2f}'

def interval(row):
    a,b=pc(row['low']),pc(row['high'])
    return a if a==b else a+'--'+b

def ci(row):
    return '['+pc(row['lo95'])+', '+pc(row['hi95'])+']'

def save(name,lines):
    (HERE/name).write_bytes(('\n'.join(lines)+'\n').encode())

boot=rows('uncertainty/bootstrap.csv')
out=[]
for i in '123':
    for m in 'AB':
        l,u=[r for r in boot if (r['panel'],r['flags'],r['metric'])==(i,'1',m+'_gain')]
        assert (l['side'],u['side'])==('low','high')
        head=f"{i} & {l['active']} & {l['mass']}" if m=='A' else ' & & '
        out.append(head+f" & {m} & {pc(l['exact'])}--{pc(u['exact'])} & {ci(l)} & {ci(u)}"+r' \\')
save('panels.tex',out)
scores={(r['rule'],r['metric']):r for r in rows('third/results.csv')}
def rule(name):
    return ' & '.join(interval(scores[name,'A_'+m]) for m in ['within','cross'])
save('rules.tex',[f'{a} & {rule(k)} & {b} & {rule(j)}'+r' \\' for a,k,b,j in [
    ('Last bit','last','A','A'),('Two flags','flags','B','B'),
    ('Projection','centroid','A shuffled','A_perm'),('Counts visible','frequency','B shuffled','B_perm'),
    ('Counts hidden','blind','A, B mean','A_mean')]])
assert rule('A_mean')==rule('B_mean')
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.5,'pdf.fonttype':42})
fig,axes=plt.subplots(1,3,figsize=(5.27,1.42),sharey=True)
curve=rows('uncertainty/curve.csv')
for i,ax in enumerate(axes,1):
    data=[r for r in curve if r['panel']==str(i)]
    x=[float(r['coverage'])*100 for r in data]
    y=[float(r['min_ceiling'])*100 for r in data]
    k=max(j for j,v in enumerate(y) if v==50)
    ax.set(xlim=(0,23),ylim=(46,76),xticks=[0,10,20],yticks=[50,60,70])
    ax.spines[['right','top']].set_visible(False)
    ax.grid(axis='y',color='#d5dde3',lw=.6)
    ax.plot(x,y,color='#18516a',lw=1.85)
    ax.scatter([x[k],x[-1]],[y[k],y[-1]],color='#b74114',s=16,zorder=4)
    ax.text(.03,.9,f'Panel {i}',weight='bold',transform=ax.transAxes)
    ax.text(x[k]+.85,47.55,f'{int(data[k]["mass"])}',color='#892e0c',fontsize=8)
    ax.text(x[-1]-.8,y[-1]-5.9,f'{int(data[-1]["mass"])}',color='#892e0c',fontsize=8,ha='center')
    ax.tick_params(length=2,pad=2)
axes[0].set_ylabel('Ceiling (%)',labelpad=2)
axes[1].set_xlabel('Coverage (% of 1,280 queries)',labelpad=2)
fig.subplots_adjust(left=.108,right=.99,wspace=.15,bottom=.29,top=.96)
fig.savefig(HERE/'figures/cost.pdf',metadata={'CreationDate':None,'ModDate':None})

