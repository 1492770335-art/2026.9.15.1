"""Share noisy terminal field responses across stocks using response directions learned at shorter horizons."""
from functools import lru_cache
import json
import sys

import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_stock_specific_terminal_screen_v1 as screen

ref,tower,onset,rel,stages=screen.ref,screen.tower,screen.onset,screen.rel,screen.stages
stage_streams=screen.stage_streams
TARGETS=(2,)
ARMS=('near_stock_directions','stock_and_field_directions','full_payoff_agreement')
D=3
OUT=ref.OUT.parent/'dense_shared_stock_field_subspace_v1'
STAGES=(*ref.model.STAGES,'shared_stock_field_subspace')


@lru_cache(maxsize=12)
def stats(day):
    var=np.zeros((50,200))
    cov=np.zeros((5,50,200))
    yy=np.zeros((5,50))
    for _,t,x,q,m,ok in screen.chunks(stage_streams(day,'rolling'),True):
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        good=gap[t+61]==gap[t]
        good&=good.sum(1,keepdims=True)>=25
        y=np.stack([cash[t+hi]-cash[t+lo] for lo,hi in ((0,5),(5,20),(20,40),(40,60),(0,60))],axis=-1)
        y-=(y*good[...,None]).sum(1,keepdims=True)/good.sum(1,keepdims=True)[...,None].clip(1)
        y*=good[...,None]
        var+=np.einsum('tsf,tsf,ts->sf',x,x,good)
        cov+=np.einsum('tsf,tsk->ksf',x,y)
        yy+=(y*y).sum(0).T
    return var,cov,yy


def subspaces(x):
    # Each source interval contributes the heterogeneous part of its supervised response.
    x=x-x.mean(1,keepdims=True)
    x/=np.linalg.norm(x,axis=(1,2),keepdims=True).clip(1e-9)
    left=np.linalg.svd(x.transpose(1,0,2).reshape(50,-1),full_matrices=False)[0][:,:6]
    right=np.linalg.svd(x.reshape(-1,200),full_matrices=False)[2][:10]
    return left,right


def fit(end):
    vx,cov,yy=[np.stack(c) for c in zip(*(stats(d) for d in range(4,end)))]
    rho=cov/np.sqrt(vx[:,None]*yy[...,None]).clip(1e-8)
    coeff=np.zeros((D,50,200))
    for parity in (0,1):
        u,v=subspaces(rho[parity::2,:3].mean(0))
        held=rho[1-parity::2]
        late=held[:,3].mean(0)
        full=held[:,4].mean(0)
        stock=u@(u.T@late)
        joint=(u.T@late)@v.T
        payoff=(u.T@full)@v.T
        agreed=np.sign(joint)*np.minimum(abs(joint),abs(payoff))*(joint*payoff>0)
        coeff+=np.stack((stock,u@joint@v,u@agreed@v))*.5
    coef=coeff*np.sqrt(yy.mean(0)[3,:,None]/vx.mean(0).clip(.001))[None]/4
    np.save(OUT/f'bank_{end}.npy',coef)


def design(streams):
    *_,end,p=streams
    out=np.zeros((*p.shape[:2],D))
    coeff=np.load(OUT/f'bank_{end}.npy')
    for rows,_,x,q,*_ in screen.chunks(streams,False):
        v=np.einsum('tsf,jsf->tsj',x,coeff)
        out[rows]=screen.neutral(v,q)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


weights=screen.weights


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    stats.cache_clear()
    for end in (6,8,12):
        fit(end)
    stages.early.run_rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        fit(16)


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
