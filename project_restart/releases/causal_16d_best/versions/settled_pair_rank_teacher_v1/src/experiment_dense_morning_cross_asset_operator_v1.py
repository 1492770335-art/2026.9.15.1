"""Estimate a directed map from morning issued forecasts to other stocks' settled errors."""
import sys
from functools import lru_cache
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_state_matched_morning_v1 as market

base,ref,tower,rel,onset,stages = market.base,market.ref,market.tower,market.rel,market.onset,market.stages
TARGETS = (1,2)
ARMS = ('reciprocal_links','directed_lead_lag','replicated_singular_modes')
STAGES = (*base.STAGES,'replicated_cross_asset_morning_operator')
OUT = base.OUT.parent/'dense_morning_cross_asset_operator_v1'
D = 6


def stage_streams(day,kind):
    if day<6:
        p = base.peers.vintage.base.path.read_p(day)
        grid = onset.settled.load(day,'time')
    else:
        grid,p = stages.streams_with_grid(day,kind,(),ref.OUT)
    return [onset.settled.load(day,'x')[:len(p)],grid,p]


def learned(x,y,mask):
    # The stock panel has no common return component. Each source keeps its identity across the day.
    x = x-x.mean(0)
    y = (y-(y*mask).sum(0)/mask.sum(0).clip(1))*mask
    cov = x.T@x/len(x)
    sd = cov.diagonal().clip(.002)**.5
    r = cov/np.outer(sd,sd)
    edge = np.linalg.solve(r+3*np.eye(50),(x/sd).T@y/len(x))/sd[:,None]
    np.fill_diagonal(edge,0.)
    return edge


def confirmed(a,b):
    u,s,v = np.linalg.svd(a,full_matrices=False)
    # A strong singular mode in one half needs directional payoff on the other half.
    n = 6
    held = np.sum((u[:,:n].T@b)*v[:n],axis=1)
    return (u[:,:n]*np.minimum(s[:n],np.maximum(held,0)))@v[:n]


def design(streams):
    raw,grid,p = streams
    pm = grid>=2401
    out = np.zeros((*p.shape[:2],2,3))
    if not pm.any():
        return out.reshape(*p.shape[:2],D)
    code = tower.curve.codec()
    for j,h in enumerate((20,60)):
        k = j+1
        samples = []
        for a,b,m,ok in tower.src.event.sessions(raw,grid):
            if grid[a]>=2401:
                continue
            old = np.arange(0,b-a-h,4)
            safe = (grid[a+old]-1)//150==(grid[a+old+h]-1)//150
            old = old[safe]
            if not len(old):
                continue
            path = m.cumsum(0)
            gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
            mask = gaps[old+h+1]==gaps[old]
            cash = path[old+h]-path[old]
            y = code[1+k]+code[4+k]*np.expm1(code[0]*cash/code[6])/code[0]
            q = p[a+old,:,k].astype(float)
            samples.append((q,y,mask,(grid[a+old]-1)//150%2))
        if not samples:
            continue
        q,y,mask,groups = [np.concatenate(v) for v in zip(*samples)]
        if any((groups==g).sum()<5 for g in (0,1)):
            continue
        q -= q.mean(1,keepdims=True)
        y -= (y*mask).sum(1,keepdims=True)/mask.sum(1,keepdims=True).clip(1)
        slope = ((q*y*mask).sum()/max(1e-8,(q*q*mask).sum())).clip(.25,3)
        err = y/slope-q
        a,b = [learned(q[groups==g],err[groups==g],mask[groups==g]) for g in (0,1)]
        matrices = []
        for sym in (1,-1):
            u,v = .5*(a+sym*a.T),.5*(b+sym*b.T)
            matrices.append(base.peers.vintage.shared(u,v))
        matrices.append(.5*(confirmed(a,b)+confirmed(b,a)))
        x = p[pm,:,k].astype(float)
        x = x-x.mean(1,keepdims=True)-q.mean(0)
        for i,w in enumerate(matrices):
            np.fill_diagonal(w,0.)
            val = x@w
            out[pm,:,j,i] = val-val.mean(1,keepdims=True)
    return out.reshape(*p.shape[:2],D)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


@lru_cache(maxsize=2)
def early(d):
    return moments(d)


def weights(history,k):
    groups = np.arange(D).reshape(2,3)
    ids = list(groups.T)
    w = np.zeros((3,D))
    for j in range(3):
        w[j,groups[k-1,j]]=.18
    return stages.regularize([early(4),early(5),*history],k-1,w,ids)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    p[...,1:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
