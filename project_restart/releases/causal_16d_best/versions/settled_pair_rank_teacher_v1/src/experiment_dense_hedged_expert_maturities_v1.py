"""Combine independently fitted event and quote experts only in unpriced stock portfolios."""
from functools import lru_cache
import sys

import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_architecture_family_portfolio_v1 as family
import experiment_dense_neural_relative_path_v1 as path
import experiment_dense_stage_revision_dynamics_v1 as stages

tower,ref,rel,onset = path.tower,path.ref,path.rel,path.onset
ROOT = stages.ROOT
OUT = ROOT/'dense_hedged_expert_maturities_v1'
TARGETS = (1,2)
ARMS = ('replicated_expert_direction','expert_maturity_span','individual_expert_edges')
STAGES = ('quote_event_gru_v1','bid_ask_side_network_v1','stage_revision_dynamics')
D = 9
MODELS = (family.event,family.side)


@lru_cache(maxsize=4)
def expert(module,cutoff):
    return family.loader(module,cutoff)


@lru_cache(maxsize=8)
def early(d,module):
    return expert(module,4)(onset.settled.load(d,'x'))


def stage_streams(d,kind):
    if kind=='rolling' and d<6:
        p=path.read_p(d)
        grid=onset.settled.load(d,'time')
    else:
        grid,p=stages.streams_with_grid(d,kind,(),ref.OUT)
    if kind=='rolling':
        fs=[early(d,m) if d<8 else np.load(family.side_path(m,d)) for m in MODELS]
        control=path.read_p(d)
    else:
        raw=onset.settled.load(d,'x')[:len(p)]
        fs=[expert(m,16)(raw) for m in MODELS]
        for v,m in zip(fs,MODELS):
            np.testing.assert_allclose(v,np.load(family.side_path(m,d))[:len(p)],rtol=0,atol=1e-4)
        control=p
    return [grid,*fs,control,p]


def design(streams):
    grid,left,right,q,p=streams
    out=np.empty((*p.shape[:2],D))
    for lo in range(0,len(p),150):
        hi=min(lo+150,len(p))
        anchor=q[lo:hi].astype(float)
        inv,ctrl=path.hedge(anchor,np.ones(anchor.shape[:2],bool))
        scale=np.sqrt(np.var(anchor,axis=1,keepdims=True)+.004)
        factors=[]
        for v in (left,right):
            val=v[lo:hi].astype(float)
            norm=scale/np.sqrt(np.var(val,axis=1,keepdims=True)+.004)
            factors.append(path.residual(val,inv,ctrl)*norm.clip(.6,1.8))
        a,b=factors
        # Paired directions from distinct neural architectures must be re-hedged after nonlinear mixing.
        shared=np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
        out[lo:hi]=np.concatenate((path.residual(shared,inv,ctrl),(a+b)*.5,(a-b)*.5),axis=2)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


@lru_cache(maxsize=2)
def warm(day):
    return moments(day)


def weights(history,k):
    i=TARGETS.index(k)
    rows=[warm(4),warm(5),*history]
    g=np.stack([s[i,1:,1:]/s[i,0,0]-np.outer(s[i,0,1:],s[i,0,1:])/s[i,0,0]**2 for s in rows])
    slope=g[:,0,1]/g[:,0,0]
    rhs=g[:,2:,1]/slope[:,None]-g[:,2:,0]
    w=np.zeros((3,D))
    for j,ids in enumerate((np.arange(3),np.arange(3,6),np.arange(3,9))):
        v=g[:,2:,2:][:,ids][:,:,ids].mean(0)
        sd=v.diagonal().clip(1e-8)**.5
        eig,vec=np.linalg.eigh(v/np.outer(sd,sd))
        basis=vec/(sd[:,None]*np.sqrt(eig.clip(0)+2))
        pay=rhs[:,ids]@basis
        avg=pay.mean(0)
        stable=avg**3/(avg**2+3*pay.var(0)/len(pay)+1e-10)
        w[j,ids]=(basis@stable).clip(-.55,.55)
    return w


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    p[...,1:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
