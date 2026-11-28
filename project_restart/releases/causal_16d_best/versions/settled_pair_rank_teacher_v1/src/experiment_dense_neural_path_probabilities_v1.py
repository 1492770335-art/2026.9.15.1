"""Learn a joint three-segment path distribution and price its innovations on disjoint dates."""
from functools import lru_cache
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy.special import softmax

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_forward_path_mixture_v1 as source
from experiment_dense_paired_pressure_clock_v1 import pressure

tower,ref,rel,strip,onset = source.tower,source.ref,source.rel,source.strip,source.onset
read_p,REFERENCE = source.read_p,source.REFERENCE
OUT = REFERENCE.parent/'dense_neural_path_probabilities_v1'
TARGETS = (2,)
ARMS = ('additive_path','path_interactions','joint_path')
WIDTH = 24
CONTROL = 6
DIM = CONTROL+5*4+5
BITS = np.array([[1. if state&bit else -1. for bit in (4,2,1)] for state in range(8)])
WALSH = np.column_stack((BITS,BITS[:,0]*BITS[:,1],BITS[:,0]*BITS[:,2],BITS[:,1]*BITS[:,2],BITS.prod(1)))


def frame(raw,m,ok,p):
    q = tower.physical(p.astype(float),tower.curve.codec())
    mean = q.mean(1,keepdims=True)
    book,imp = pressure(raw,ok)
    t = np.arange(len(m))
    path = m.cumsum(0)
    past = [path-path[(t-h).clip(0)] for h in (4,16,48)]
    age = t[:,None]-np.maximum.accumulate(np.where((abs(m)>.003)|~ok,t[:,None],0),axis=0)
    def market(v):
        return np.broadcast_to(v.mean(1,keepdims=True),v.shape)
    x = np.concatenate((q-mean,np.broadcast_to(mean,q.shape),book,imp,market(book),market(imp),
                        np.stack((*past,np.tanh(age/12),market(past[1])),axis=2)),axis=2)
    return x,q


@lru_cache(maxsize=12)
def sample(day):
    raw,grid,y = [onset.settled.load(day,k) for k in ('x','time','y')]
    p = read_p(day)
    v = p[...,2].astype(float)-p[...,2].mean(dtype=float)
    real = y[...,2].astype(float)-y[...,2].mean(dtype=float)
    slope = (v*real).sum()/(v*v).sum()
    err = real/max(.05,slope)-v
    data = []
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        x,q = frame(raw[a:b],m,ok,p[a:b])
        t = np.arange(50+(day*3)%11,b-a-60,11)
        gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
        keep = gaps[t+61]==gaps[t]
        path = m.cumsum(0)
        near = q[t,:,1]
        distal = .5*(q[t,:,2]-near)
        states = sum(((path[t+h]-path[t+h-20])>baseline).astype(int)*bit
                     for h,baseline,bit in ((20,near,4),(40,distal,2),(60,distal,1)))
        data.append((x[t].astype(np.float32),states,keep,err[a+t]))
    return tuple(np.concatenate(values) for values in zip(*data))


def network_params(x,y,ids):
    torch.manual_seed(8731+len(ids))
    net = nn.Sequential(nn.Linear(len(ids),WIDTH),nn.Tanh(),nn.Linear(WIDTH,8))
    opt = torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.055)
    rng = np.random.default_rng(357)
    bits = torch.tensor((BITS>0).astype(np.float32))
    inp = torch.from_numpy(x[:,ids].copy())
    labels = torch.from_numpy(y)
    for _ in range(190):
        ix = rng.integers(len(x),size=384)
        z = net(inp[ix])
        paths = z.softmax(-1)@bits
        loss = F.cross_entropy(z,labels[ix])+.7*F.binary_cross_entropy(paths.clamp(1e-5,1-1e-5),bits[labels[ix]])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return np.concatenate([v.detach().numpy().ravel() for v in net.parameters()])


def probs(x,params,n):
    w,b,v,c = np.split(params,np.cumsum([n*WIDTH,WIDTH,WIDTH*8]))
    h = np.tanh(x[:,:,:n]@w.reshape(WIDTH,n).T+b)
    return softmax(h@v.reshape(8,WIDTH).T+c,axis=2)


def param_size(n):
    return n*WIDTH+WIDTH+WIDTH*8+8


def coord(x,model):
    mean,sd = np.split(model[:2*DIM],2)
    x = np.clip((x-mean)/sd,-6,6)
    k = 2*DIM+param_size(CONTROL)
    prior = probs(x,model[2*DIM:k],CONTROL)
    posterior = probs(x,model[k:k+param_size(DIM)],DIM)
    return (posterior-prior)@WALSH


def fit(train,calibrate):
    x,y = [np.concatenate([v[k][v[2]] for v in train]) for k in (0,1)]
    mean,sd=x.mean(0,dtype=float),x.std(0,dtype=float).clip(.015)
    x=np.clip((x-mean)/sd,-6,6).astype(np.float32)
    model = np.r_[mean,sd,network_params(x,y,np.arange(CONTROL)),network_params(x,y,np.arange(DIM))]
    rows = []
    for feats,_,good,err in calibrate:
        z = coord(feats,model)
        # Keep the quoted curves as explicit nuisance variables in both spatial components.
        v = np.concatenate((feats[:,:,:CONTROL],z,err[:,:,None]),axis=2)
        avg = (v*good[...,None]).sum(1)/good.sum(1,keepdims=True).clip(1)
        relpart=(v-avg[:,None])[good]
        rows.append(np.stack((np.cov(relpart,rowvar=False,bias=True),np.cov(avg[good.sum(1)>35],rowvar=False,bias=True))))
    rows=np.stack(rows)
    n=CONTROL+7
    weights=np.zeros((2,3,n))
    for mode in range(2):
        g=rows[:,mode].mean(0)
        for arm,ids in enumerate((np.arange(3),np.arange(3,7),np.arange(7))):
            ix=CONTROL+ids
            proj=np.eye(n)[:,ix]
            ctrl=g[:CONTROL,:CONTROL]
            proj[:CONTROL]=-np.linalg.solve(ctrl+.08*np.diag(ctrl.diagonal().clip(1e-6)),g[:CONTROL,ix])
            cov=proj.T@g[:n,:n]@proj
            slope=rows[:,mode,:n,-1]@proj
            avg=slope.mean(0)
            stable=avg**3/(avg**2+3*slope.var(0)/len(rows)+1e-10)
            weights[mode,arm]=proj@np.linalg.solve(cov+2*np.diag(cov.diagonal().clip(1e-6)),stable)
    return np.r_[model,weights.ravel()]


def train(end):
    records=[sample(day) for day in range(4,end)]
    a,b=records[::2],records[1::2]
    return np.stack((fit(a,b),fit(b,a)))


def signals(raw,grid,p,bank):
    out=np.zeros((*p.shape[:2],3,1))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        x,_=frame(raw[a:b],m,ok,p[a:b])
        for model in bank:
            weights=model[-2*3*(CONTROL+7):].reshape(2,3,CONTROL+7)
            for lo in range(0,b-a,128):
                hi=min(lo+128,b-a)
                xi=x[lo:hi]
                z=np.concatenate((xi[:,:,:CONTROL],coord(xi,model)),axis=2)
                avg=(z*ok[lo:hi,:,None]).sum(1,keepdims=True)/ok[lo:hi].sum(1,keepdims=True).clip(1)[...,None]
                out[a+lo:a+hi,:,:,0] += .5*((z-avg)@weights[0].T+avg@weights[1].T)
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
