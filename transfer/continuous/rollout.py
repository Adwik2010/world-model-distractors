"""Recreate endpoint predictions from pin-verified state dictionaries and physics."""
import argparse
import csv
import hashlib
import io
import itertools
import math
import time
import urllib.request
from pathlib import Path

import numpy as np
import scipy
from scipy.integrate import solve_ivp
import torch
from torch.nn.functional import linear

ROOT = Path(__file__).resolve().parent
BASE = ("https://media.githubusercontent.com/media/Physics-aware-AI/Symplectic-ODENet/"
        "9ccc0bbea143920e5c6f1e1d0cca24e99e254e9a/experiment-single-embed/")
CHECKPOINTS = {
    'naive': ('naive_ode',2590019,'cbc0d62b63b8a13b5383a5d4ad73e2108d96b1a6969506268fa63b7d20ccd420'),
    'geometric': ('baseline_ode',1827324,'b1ca376e4a9bd1538ee0d9c95a05fcdb1bb3c86bb564bed0f963cc8950ca8fa1'),
    'unstructured': ('hnn_ode',1545016,'d2767806b62f1e7bde79f85838a80d5d069548728fa8f14f5c07d93534f270be'),
    'structured': ('hnn_ode-struct',544002,'3e1c68fd8f668d10d6c4ebe7c321b2cc0f6818ae10dc232d5f6aa769df843e96'),
}
DT = .05
RATES = range(-7,8,2)
PLANS = [''.join(bits) for bits in itertools.product("01",repeat=10) if bits.count('1')==5]
ALL = PLANS + ['u%+d'%i for i in range(-2,3)]


def read_weights(directory, download):
    model = {}
    for name,(tag,size,digest) in CHECKPOINTS.items():
        path = directory / ('single_'+tag+'.tar')
        if not path.is_file() and download:
            with urllib.request.urlopen(BASE+'pend-'+tag+'-rk4-p4.tar', timeout=40) as f:
                data = f.read(size+1)
        else:
            data = path.read_bytes()
        if len(data)!=size or hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(f'Unexpected checkpoint {path}')
        if not path.is_file():
            directory.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        tensors = torch.load(io.BytesIO(data),map_location='cpu',weights_only=True)
        assert all(w.dtype==torch.float32 and not w.requires_grad and torch.isfinite(w).all()
                   for w in tensors.values())
        print(name, sum(w.numel() for w in tensors.values()), 'frozen parameters')
        model[name] = tensors
    return model


def mlp(weights, kind, z):
    for level in range(1,4):
        stem = f'{kind}_net.linear{level}.'
        z = linear(z,weights[stem+'weight'],weights[stem+'bias'])
        if level!=3 or kind=='M':
            z = torch.tanh(z)
    return .1 + z.square() if kind=='M' else z


def field(w, x, u):
    """Reduced single-angle equations. Differentiate w.r.t. the state only."""
    state_action = torch.cat((x,u),dim=1)
    if 'M_net.linear1.weight' not in w:
        return mlp(w,'H',state_action)
    q = x[:,:2].detach().requires_grad_()
    inv = mlp(w,'M',q)
    d_inv = torch.autograd.grad(inv.sum(),q)[0]
    p = x[:,2:]/inv.detach()
    tangent = torch.cat((-q[:,1:],q[:,:1]),dim=1).detach()
    if 'g_net.linear1.weight' not in w:
        speed, dp = mlp(w,'H',state_action).chunk(2,dim=1)
    else:
        if 'V_net.linear1.weight' in w:
            pot = mlp(w,'V',q)
            gradient = d_inv * (.5*p.square()) + torch.autograd.grad(pot.sum(),q)[0]
            speed = p * inv.detach()
        else:
            canonical = torch.cat((q.detach(),p),dim=1).requires_grad_()
            energy = mlp(w,'H',canonical)
            grad = torch.autograd.grad(energy.sum(),canonical)[0]
            gradient, speed = grad[:,:2],grad[:,2:]
        dp = -(gradient*tangent).sum(1,keepdim=True) + mlp(w,'g',q.detach())*u
    dq = speed * tangent
    acceleration = inv.detach()*dp + p*(d_inv*dq).sum(1,keepdim=True)
    return torch.cat((dq,acceleration),dim=1)


def check_field(w):
    """Compare each field with NumPy and centered differences at fixed momentum."""
    def net(key,*cols):
        z = np.column_stack(cols)
        for i in (1,2,3):
            name = key+'_net.linear'+str(i)
            z = z @ w[name+'.weight'].numpy().astype(float).T + w[name+'.bias'].numpy()
            if i<3:
                z = np.tanh(z)
        return .1 + np.tanh(z)**2 if key=='M' else z
    rng = np.random.default_rng(141)
    q,v,u = rng.uniform(low=[-3,-6,-2],high=[3,6,2],size=(32,3)).T[:,:,None]
    x = np.column_stack([np.cos(q),np.sin(q),v])
    y = field(w,torch.FloatTensor(x),torch.FloatTensor(u)).numpy()
    if 'M_net.linear1.weight' not in w:
        target = net('H',x,u)
    else:
        inv = lambda a: net('M',np.cos(a),np.sin(a))
        eps = 1e-5
        p = v/inv(q)
        if 'g_net.linear1.weight' not in w:
            speed,dp = np.hsplit(net('H',x,u),2)
        else:
            def energy(a,m):
                if 'V_net.linear1.weight' in w:
                    return .5*m*m*inv(a) + net('V',np.cos(a),np.sin(a))
                return net('H',np.cos(a),np.sin(a),m)
            speed = (energy(q,p+eps)-energy(q,p-eps))/(2*eps)
            dp = net('g',x[:,:2])*u - (energy(q+eps,p)-energy(q-eps,p))/(2*eps)
        def obs(t):
            a = q+t*speed
            return np.column_stack((np.cos(a),np.sin(a),(p+t*dp)*inv(a)))
        target = (obs(eps)-obs(-eps))/(2*eps)
    np.testing.assert_allclose(y,target,atol=1e-4,rtol=5e-5)
    return np.max(np.abs(y-target))


def rk38(rhs,x,h):
    # Fourth order Runge-Kutta 3/8 rule, torchdiffeq fixed-grid RK4 convention.
    a = rhs(x)
    b = rhs(x + (h/3)*a)
    c = rhs(x + h*(b - a/3))
    d = rhs(x + h*(a - b + c))
    return x + (h/8)*(a+3*(b+c)+d)


def source_step(x,u):
    def rhs(t,y):
        return [y[1],-15*np.sin(y[0]+np.pi)+3*u]
    sol = solve_ivp(rhs,(0.,DT),x)
    assert sol.success and sol.t[-1]==DT
    return sol.y[:,-1]


def wrapped(q, gym=False):
    s,c = np.sin(q),np.cos(q)
    if gym:
        s,c = s.astype(np.float32),c.astype(np.float32)
    return np.arctan2(s.astype(float),c.astype(float))


def run_grid(models,hold):
    cases = list(itertools.product(RATES,ALL if hold else ALL[-5:]))
    programs = [(int(p[1:]),)*10 if p.startswith('u') else tuple(4*int(b)-2 for b in p)
                for j,p in cases]
    rate = np.array([j/9 for j,p in cases])
    y = np.column_stack((rate*0, rate))
    ref, fine, semi, gym = [y.copy() for _ in range(4)]
    touched = np.zeros(len(rate),dtype=bool)
    initial = torch.FloatTensor(np.column_stack((np.ones_like(rate),0*rate,rate)))
    pred = {name:initial for name in models}
    # Reuse identical prefixes only for the source ODE integration.
    for i in range(10 if hold else 1):
        raw = np.array([p[i] for p in programs],dtype=float)
        keys = [(j,seq[:i+1]) for (j,_),seq in zip(cases,programs)]
        first = {key:n for n,key in enumerate(keys)}
        take = [first[k] for k in keys]
        u = torch.FloatTensor(raw[:,None])
        for _ in range(max(1,hold)):
            for n in first.values():
                ref[n] = source_step(ref[n],raw[n])
            ref = ref[take]
            for _sub in range(8):
                fine = rk38(lambda y: np.column_stack((y[:,1],15*np.sin(y[:,0])+3*raw)),fine,DT/8)
            for a in [semi,gym]:
                a[:,1] += DT*(15*np.sin(a[:,0])+3*raw)
                if a is gym:
                    touched |= abs(a[:,1])>=8
                    a[:,1] = a[:,1].clip(-8,8)
                a[:,0] += DT*a[:,1]
            for name,w in models.items():
                pred[name] = rk38(lambda x:field(w,x,u),pred[name],DT)
    columns = {'source':wrapped(ref[:,0]),'fine':wrapped(fine[:,0]),
               'unbounded':wrapped(semi[:,0]),'gym':wrapped(gym[:,0],gym=True),'clipped':touched*1}
    for name,state in pred.items():
        c,s,v = state.numpy().astype(float).T
        radius = np.hypot(s,c)
        assert np.all(np.isfinite(state.numpy())) and min(radius)>1e-8
        columns[name] = np.arctan2(s,c)
        columns[name+'_radius'] = radius
        columns[name+'_speed'] = v
    return [{'hold':hold,'ninths':j,'plan':plan,**{k:arr[n] for k,arr in columns.items()}}
            for n,(j,plan) in enumerate(cases)]


def validate(rows,directory):
    for hold in [1,2,4]:
        path = directory / ('native'+('' if hold==4 else str(hold))+'.csv')
        with path.open() as f:
            native = list(csv.DictReader(f))
        balanced = [r for r in rows if r['hold']==hold and not r['plan'].startswith('u')]
        assert len(native)==len(balanced)==2016
        errors = []
        for a,b in zip(native,balanced):
            assert (int(a['ninths']),a['plan'])==(b['ninths'],b['plan'])
            assert int(a['quadrant'])==int((b['gym']%math.tau)/(math.pi/2))
            errors.append(abs(float(a['angle'])-b['gym']))
        assert max(errors)<1e-6
        print('Matched 2016 native rows, hold',hold,'max angle difference',max(errors))


if __name__=='__main__':
    start = time.process_time()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument('--weights',type=Path,default=ROOT.parent/'weights')
    parser.add_argument('--download',action='store_true')
    parser.add_argument('--native',type=Path)
    parser.add_argument('--out',type=Path,default=ROOT/'endpoints.csv')
    args = parser.parse_args()
    print('CPU',torch.__version__,scipy.__version__,np.__version__)
    models = read_weights(args.weights,args.download)
    for name,w in models.items():
        print(name,'maximum absolute field discrepancy',check_field(w))
    rows = []
    for hold in (0,1,2,4):
        rows.extend(run_grid(models,hold))
        print('Completed hold',hold,'CPU seconds',time.process_time()-start,flush=True)
    if args.native:
        validate(rows,args.native)
    with args.out.open('w',newline='') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
