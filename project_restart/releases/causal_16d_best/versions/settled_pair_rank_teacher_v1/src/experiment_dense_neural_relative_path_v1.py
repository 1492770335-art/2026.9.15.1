"""Train sign and magnitude heads on stock paths hedged against the issued forecast curve."""
from functools import lru_cache
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_neural_path_probabilities_v1 as pathnet

tower,ref,rel,strip,onset = pathnet.tower,pathnet.ref,pathnet.rel,pathnet.strip,pathnet.onset
read_p,REFERENCE = pathnet.read_p,pathnet.REFERENCE
OUT = REFERENCE.parent/'dense_neural_relative_path_v1'
TARGETS = (2,)
ARMS = ('hedged_leg_direction','hedged_leg_value','replicated_hedged_value')
DIM,W = pathnet.DIM,24


def hedge(q,valid):
    ctrl=np.concatenate((np.ones_like(q[:,:,:1]),q),axis=2).astype(float)
    xt=ctrl.swapaxes(1,2)*valid[:,None,:]
    return np.linalg.pinv(xt@ctrl,hermitian=True,rcond=1e-7)@xt,ctrl


def residual(x,inv,ctrl):
    return x-ctrl@(inv@x)


@lru_cache(maxsize=12)
def sample(day):
    raw,grid = [onset.settled.load(day,k) for k in ('x','time')]
    p=read_p(day)
    rows=[]
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        x,_=pathnet.frame(raw[a:b],m,ok,p[a:b])
        t=np.arange(50+day%7,b-a-60,7)
        price=m.cumsum(0)
        gap=np.vstack((np.zeros(50),(~ok).cumsum(0)))
        good=gap[t+61]==gap[t]
        inv,ctrl=hedge(p[a+t],good)
        cash=np.stack([price[t+h]-price[t+h-20] for h in (20,40,60)],axis=2)
        y=residual(cash,inv,ctrl)
        rows.append((x[t],y,good))
    return tuple(np.concatenate(r).astype(np.float32) for r in zip(*rows))


def fit(days):
    rows=[sample(d) for d in days]
    x,y,ok=[np.concatenate(part) for part in zip(*rows)]
    keep=ok.astype(bool)
    xs=x[keep]
    mu=xs.mean(0,dtype=float);sd=xs.std(0,dtype=float).clip(.02)
    scale=np.sqrt(np.mean(y[keep]**2,axis=0)).clip(.03)
    inputs=torch.from_numpy(np.clip((xs-mu)/sd,-6,6).astype(np.float32))
    targets=torch.from_numpy((y[keep]/scale).astype(np.float32))
    torch.manual_seed(47915)
    model=nn.Sequential(nn.Linear(DIM,W),nn.Tanh(),nn.Linear(W,9))
    opt=torch.optim.AdamW(model.parameters(),lr=.0025,weight_decay=.12)
    rng=np.random.default_rng(27941)
    for _ in range(180):
        idx=rng.integers(len(inputs),size=512)
        yy=targets[idx]
        logit,positive,negative=model(inputs[idx]).chunk(3,dim=1)
        pos=yy>0
        magnitude=torch.where(pos,F.softplus(positive),F.softplus(negative))
        expected=logit.sigmoid()*F.softplus(positive)-(1-logit.sigmoid())*F.softplus(negative)
        loss=F.binary_cross_entropy_with_logits(logit,pos.float())+.35*F.huber_loss(magnitude,yy.abs())+.45*F.huber_loss(expected,yy)
        opt.zero_grad();loss.backward();opt.step()
    return np.concatenate([mu,sd,scale]+[v.detach().numpy().ravel() for v in model.parameters()])


def train(end):
    return np.stack([fit(range(start,end,2)) for start in (4,5)])


def leg_predictions(x,model):
    mu,sd,scale,w,b,head,bias=np.split(model,np.cumsum((DIM,DIM,3,DIM*W,W,9*W)))
    hidden=np.tanh(np.clip((x-mu)/sd,-6,6)@w.reshape(W,DIM).T+b)
    logit,positive,negative=np.split(hidden@head.reshape(9,W).T+bias,3,axis=2)
    prob=1/(1+np.exp(-logit))
    direction=(2*prob-1)*scale*.7
    value=(prob*np.logaddexp(0,positive)-(1-prob)*np.logaddexp(0,negative))*scale
    return direction,value


def infer(x,model):
    direction,value=leg_predictions(x,model)
    return np.stack((direction.sum(2),value.sum(2)),axis=2)


def signals(raw,grid,p,bank):
    out=np.zeros((*p.shape[:2],3,1))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        x,_=pathnet.frame(raw[a:b],m,ok,p[a:b])
        for lo in range(0,len(x),128):
            hi=min(lo+128,len(x))
            inv,ctrl=hedge(p[a+lo:a+hi],ok[lo:hi])
            left,right=[residual(infer(x[lo:hi],model),inv,ctrl) for model in bank]
            replicated=np.where(left[:,:,1]*right[:,:,1]>0,np.sign(left[:,:,1])*
                                np.minimum(abs(left[:,:,1]),abs(right[:,:,1])),0.)
            pred=np.concatenate(((left+right)*.5,replicated[:,:,None]),axis=2)
            out[a+lo:a+hi,:,:,0]=residual(pred,inv,ctrl)*ok[lo:hi,:,None]
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
