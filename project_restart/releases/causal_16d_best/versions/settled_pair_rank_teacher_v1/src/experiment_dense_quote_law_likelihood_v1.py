"""Calibrate the expert's latent quote categories with an ordinal likelihood on previous dates."""
from functools import lru_cache
import sys

import numpy as np
import torch
from scipy.special import softmax

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_settled_side_calibration_v1 as online

stages,tower,rel,onset,side = online.stages,online.tower,online.rel,online.onset,online.side
F = 6
TARGETS = (1,2)
ARMS = ('event_odds','conditional_size','combined_law')
OUT = stages.ROOT/'dense_quote_law_likelihood_v1'


def frozen_size(day):
    return 4 if day<8 else 8 if day<12 else 12 if day<14 else 14


def regressors(p,mu,vol,spread):
    drift = p[...,2]-p[...,0]
    tilt = np.tanh((p*mu).sum(-1))
    # Features have the same meaning on either quote side. Side-specific biases can shift over time.
    return np.stack((np.ones_like(drift),drift,tilt,drift[:,:,::-1],
              np.broadcast_to(np.tanh((vol-1)*2)[...,None],drift.shape),
              np.broadcast_to(np.tanh((spread-2)/3)[...,None],drift.shape)),axis=-1)


def data(day):
    raw,grid,y = [onset.settled.load(day,k) for k in ('x','time','y')]
    p,mu,v,sp,tick = online.law(raw,frozen_size(day))
    for a,b,_,ok in tower.src.event.sessions(raw,grid):
        t = np.arange(30+(day*3)%11,b-a-60,11)
        gap = np.vstack((np.zeros(50),(~ok).cumsum(0)))
        live = gap[t+61]==gap[t]
        label = side.labels(y[a:b],sp[a:b],tick[a:b],v[a:b],t)
        for j in range(4):
            prob,mean = p[a+t,:,:,j],mu[a+t,:,:,j]
            x = regressors(prob,mean,v[a+t],sp[a+t])[live].reshape(-1,F).astype(float)
            yield j,x,prob[live].reshape(-1,3).astype(float),mean[live].reshape(-1,3).astype(float),label[:,:,:,j][live].ravel()


@lru_cache(maxsize=12)
def moments(day):
    grad = np.zeros((4,2,F))
    fisher = np.zeros((4,2,F,2,F))
    size_cov = np.zeros((4,3,F,F))
    size_grad = np.zeros((4,3,F))
    counts = np.zeros(4)
    for j,x,p,mu,y in data(day):
        cls = (y>.20).astype(int)-(y<-.20).astype(int)+1
        obs = np.eye(3)[cls]
        ids = [0,2]
        for i,c in enumerate(ids):
            grad[j,i] += x.T@(obs[:,c]-p[:,c])
            for k,h in enumerate(ids):
                fisher[j,i,:,k,:] += (x.T*(p[:,c]*((i==k)-p[:,h])))@x
        for c in range(3):
            keep = cls==c
            z = x[keep]
            size_cov[j,c] += z.T@z
            size_grad[j,c] += z.T@(y[keep]-mu[keep,c]).clip(-2.5,2.5)
        counts[j] += len(y)
    return tuple(arr/counts.reshape((4,)+(1,)*(arr.ndim-1)) for arr in (
        grad.reshape(4,2*F),fisher.reshape(4,2*F,2*F),size_grad,size_cov))


def fit(end):
    rows = [moments(d) for d in range(4,end)]
    co = []
    for grads,grams in ((0,1),(2,3)):
        grad = np.stack([r[grads] for r in rows])
        cov = np.mean([r[grams] for r in rows],axis=0)
        avg = grad.mean(0)
        reliable = avg**3/(avg**2+3*grad.var(0)/len(rows)+1e-12)
        reg = np.eye(cov.shape[-1])*np.maximum(np.diagonal(cov,axis1=-2,axis2=-1)[...,None,:],.004)
        w = np.linalg.solve(cov+.45*reg,reliable[...,None])[...,0]
        co.append(w.reshape(4,-1,F).clip(-1,1))
    return np.concatenate(co,axis=1)


def calibrated(x,p,mu,weights):
    logodds = x@weights[:2].T
    delta = np.stack((logodds[...,0],np.zeros_like(logodds[...,0]),logodds[...,1]),axis=-1)
    updated_p = softmax(np.log(p.clip(1e-8))+delta,axis=-1)
    new_mu = mu+x@weights[2:].T
    new_mu[...,0] = new_mu[...,0].clip(max=-.2)
    new_mu[...,1] = new_mu[...,1].clip(-.2,.2)
    new_mu[...,2] = new_mu[...,2].clip(min=.2)
    return updated_p,new_mu


def train(end):
    size = 4 if end==6 else end
    return np.r_[size,fit(end).ravel()]


def signals(raw,grid,p,bank):
    prob,mean,v,sp,_ = online.law(raw,int(bank[0]))
    weights = bank[1:].reshape(4,5,F)
    z = []
    for j in range(4):
        pj,mj = prob[:,:,:,j],mean[:,:,:,j]
        x = regressors(pj,mj,v,sp)
        new,mu = calibrated(x,pj,mj,weights[j])
        odds = ((new-pj)*mj).sum(-1)
        size = ((mu-mj)*pj).sum(-1)
        joint = (new*mu-pj*mj).sum(-1)
        sides = np.stack((odds,size,joint),axis=-1)
        z.append((sides[:,:,0]-sides[:,:,1])*.5*v[...,None])
    return np.stack((z[1],.57*z[2]+.43*(side.RATIO*z[1]+z[3])),axis=-1)


def predict(raw,grid,p,params):
    return tower.strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)

ref,strip = online.ref,tower.strip
REFERENCE = ref.OUT


def read_p(day):
    p = ref.read_p(day)
    if 8<=day<16:
        p = p.copy()
        p[...,0] += tower.src.prior.base.ref.short_market_changes()[day][:,None]
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
