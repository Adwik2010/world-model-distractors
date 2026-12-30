from arena.build import Arena, PROGRAM, designs, DT, Vec2d
from itertools import combinations
import numpy as np
import math

class Servo(Arena):
    def __init__(self,damp=.01,lag=.5,gain=40):
        self.damp,self.lag,self.gain=damp,lag,gain
    def reset(self,*args,**kwargs):
        super().reset(*args,**kwargs)
        self.space.damping=self.damp
        self.previous=Vec2d(0.,0.)
        return self.state()
    def step(self,dxdy):
        u=Vec2d(*map(float,dxdy))*self.gain/(10*DT)
        for _ in range(10):
            self.agent.velocity=(1.-self.lag)*u+self.lag*self.previous
            self.previous=u
            self.space.step(DT)
        return self.state()

def trial(params,**kwargs):
    init,h,cmd=params
    states=[]; rgb=[]; t=[]; ag=[]; contacts=[]
    for p in cmd[0]:
        a=Servo(**kwargs)
        a.reset(*init)
        a.execute(h.reshape(-1,2))
        assert a.contacts==0
        states.append(a.execute(p))
        contacts.append(a.contacts)
        y=a.rgb()
        rgb.append(y.astype(np.int32) @ np.array([1,256,65536],np.int32))
        circle,=a.agent.shapes
        a.space.remove(circle)
        t.append(a.rgb().tobytes())
        a.space.add(circle)
        a.space.remove(*a.polys)
        ag.append(a.rgb().tobytes())
    m={};x={}
    for i,j in combinations(range(10),2):
        if t[i]==t[j]: continue
        same=PROGRAM[i][-1]==PROGRAM[j][-1]
        if same != (ag[i]==ag[j]): continue
        d=states[i]-states[j]
        dist=np.array([np.count_nonzero(rgb[i]!=rgb[j]),np.linalg.norm(d[2:4]),abs(math.degrees(math.remainder(d[4],math.tau)))])
        if dist[0]==0: continue
        if not same and PROGRAM[i][-1]=='1':i,j=j,i
        (m if same else x)[i,j]=dist
    return m,x,np.array(states),contacts

def quads(m,x):
    for i,j in m:
        if PROGRAM[i][-1]=='1':continue
        for r,s in m:
            if PROGRAM[r][-1]=='0':continue
            for k,l in [(r,s),(s,r)]:
                if (i,k) in x and (j,l) in x:
                    yield (i,j,k,l),np.stack((m[i,j],m[r,s],x[i,k],x[j,l]))

if __name__=='__main__':
    for kw in [dict(),dict(damp=.001),dict(damp=.1),dict(damp=.000001),dict(damp=0),dict(damp=.01,lag=.3)]:
        print(kw,flush=True)
        widths=np.array([[100,1,.5],[50,.5,.25],[200,2,1],[100,2,1]])
        hits=np.zeros(len(widths));best=[];counts=[]
        for n,params in enumerate(designs(8,7001)):
            m,x,s,c=trial(params,**kw)
            qs=list(quads(m,x))
            if n==0: print(s[:,:5].round(2),c,len(qs),flush=True)
            if not qs:continue
            ds=np.array([d for _,d in qs])
            diff=np.ptp(ds,axis=1)
            counts.append(len(m))
            hits+=np.any(np.all(np.ptp(np.floor(ds[:,None,:,:]/widths[None,:,None,:]),axis=2)==0,axis=-1),axis=0)
            best.append(diff[np.argmin((diff/widths[0]).max(axis=1))])
        print(hits,counts,np.round(best,3),flush=True)
