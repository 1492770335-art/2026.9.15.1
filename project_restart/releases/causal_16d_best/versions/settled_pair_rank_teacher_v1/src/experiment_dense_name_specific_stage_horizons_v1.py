"""Fit stock-specific, partially pooled maturity responses to four independent medium-forecast revisions."""
from functools import lru_cache
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_stage_news_peer_propagation_v1 as peer
import prepare_dense_stage_news_peer_propagation_reference_v1 as ref

prior,tower,rel,onset,stages = peer.prior,peer.tower,peer.rel,peer.onset,peer.stages
TARGETS = (2,)
ARMS = ('measured_horizon_response','individual_horizon_response','clustered_horizon_response')
OUT = ref.OUT.parent/'dense_name_specific_stage_horizons_v1'
STAGES = (*peer.STAGES,'name_specific_stage_horizons')
N = 4
D = 50*N


def stage_streams(day,kind):
    return stages.streams_with_grid(day,kind,prior.SOURCES,ref.OUT)


def features(streams):
    return prior.design(streams)[:,:,1:8:2]


@lru_cache(maxsize=1)
def horizon_prior():
    groups = []
    for day in range(4):
        raw,grid = [onset.settled.load(day,k) for k in ('x','time')]
        cov = np.zeros(50)
        var = np.zeros(50)
        for a,b,move,ok in tower.src.event.sessions(raw,grid):
            t = np.arange(day%20,b-a-60,20)
            price = move.cumsum(0)
            gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
            good = gaps[t+61]==gaps[t]
            near,late = price[t+20]-price[t],price[t+60]-price[t+20]
            near -= (near*good).sum(1,keepdims=True)/good.sum(1,keepdims=True).clip(1)
            late -= (late*good).sum(1,keepdims=True)/good.sum(1,keepdims=True).clip(1)
            cov += (near*late*good).sum(0)
            var += (near**2*good).sum(0)
        groups.append(cov/var.clip(1e-8))
    mean = np.mean(groups,0)
    x = mean-mean.mean()
    return (x**3/(x**2+np.var(groups,0)/4+1e-8)).clip(-.8,.8)


def moments(day):
    streams = stage_streams(day,'rolling')
    x = features(streams)
    p,y = streams[-1][...,2],onset.settled.load(day,'y')[...,2]
    g = np.zeros((3+D,3+D))
    for stock in range(50):
        values = np.column_stack((np.ones(len(x)),p[:,stock],y[:,stock],x[:,stock]))
        block = values.T@values
        ix = np.r_[np.arange(3),3+stock*N+np.arange(N)]
        g[np.ix_(ix,ix)] += block
    return g[None]


def weights(history,k):
    natural = np.tile(horizon_prior()[:,None],(1,N))
    w = np.stack((.5*natural,.25*natural,.25*natural))
    rows = []
    for data in history:
        g = data[0]/data[0,0,0]
        cov = g[1:,1:]-np.outer(g[0,1:],g[0,1:])
        if cov.diagonal()[2:].sum()>1e-9:
            rows.append(cov)
    if len(rows)<2:
        return w.reshape(3,D)
    cov = np.stack(rows)
    response = (cov[:,2:,1]/(cov[:,0,1]/cov[:,0,0])[:,None]-cov[:,2:,0]).reshape(-1,50,N)
    risk = cov.diagonal(axis1=1,axis2=2)[:,2:].reshape(-1,50,N).clip(1e-12)
    # Center the estimated slope on each date to avoid relearning the existing pooled transfer.
    global_beta = response.sum(1)/risk.sum(1)
    deviation = response-risk*global_beta[:,None,:]
    mu = deviation.mean(0)
    noise = deviation.var(0)/len(deviation)
    size = risk.mean(0)
    individualized = mu**3/(mu**2+5*noise+1e-16)/(size+2*size.mean(0))
    w[1] += individualized.clip(-1.,1.)
    # Pool names by similarity in the first four days' observed return correlations.
    graph = abs(peer.geometry()[1][0])
    graph /= graph.sum(1,keepdims=True).clip(1e-9)
    pooled = graph@deviation
    mean = pooled.mean(0)
    adjustment = mean**3/(mean**2+4*pooled.var(0)/len(rows)+1e-16)/(graph@size+size.mean(0))
    w[2] += adjustment.clip(-1.,1.)
    w -= (w*size).sum(1,keepdims=True)/size.sum(0)
    return w.reshape(3,D)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    p[...,2] += np.einsum('tsj,sj->ts',features(streams),w.reshape(50,N)).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
