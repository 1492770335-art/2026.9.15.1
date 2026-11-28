"""Update the delayed stock response to market factors using only completed five-tick returns."""
import sys
from functools import lru_cache
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_morning_cross_asset_operator_v1 as cross

ref,tower,rel,onset,stages = cross.ref,cross.tower,cross.rel,cross.onset,cross.stages
TARGETS = (1,2)
ARMS = ('delayed_response','directional_response','change_from_historical_response')
OUT = cross.OUT.parent/'dense_live_delayed_factor_exposure_v1'
STAGES = (*cross.base.STAGES,'intraday_factor_response')
D = 6
stage_streams = cross.stage_streams
LAGS = (1,2,4)


def blocks(m,ok):
    path = m.cumsum(0)
    gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
    ends = np.arange(5,len(m),5)
    r = (path[ends]-path[ends-5])*(gaps[ends+1]==gaps[ends-5])
    return ends,r


@lru_cache(maxsize=1)
def basis():
    cov = np.zeros((50,50)); count = 0
    for day in range(4):
        raw,grid = [onset.settled.load(day,k) for k in ('x','time')]
        for a,b,m,ok in tower.src.event.sessions(raw,grid):
            _,r = blocks(m,ok)
            cov += r.T@r
            count += len(r)
    cov /= count
    sd = np.sqrt(cov.diagonal()).clip(.001)
    eig,v = np.linalg.eigh(cov/np.outer(sd,sd))
    return sd,v[:,-7:],eig[-7:]


def stats(r,axes,eig):
    f = (r@axes)/np.sqrt(eig)
    unspanned = r-(r@axes)@axes.T
    cov = np.zeros((len(r),2,50,len(eig)))
    for lag in LAGS:
        # Separate factor-leading-stock and stock-leading-factor cross covariance.
        cov[lag:,0] += unspanned[lag:,:,None]*f[:-lag,None,:]/len(LAGS)
        cov[lag:,1] += unspanned[:-lag,:,None]*f[lag:,None,:]/len(LAGS)
    return cov


@lru_cache(maxsize=1)
def prior():
    sd,axes,eig = basis()
    estimates = []
    for day in range(4):
        raw,grid = [onset.settled.load(day,k) for k in ('x','time')]
        for a,b,m,ok in tower.src.event.sessions(raw,grid):
            _,r = blocks(m,ok)
            estimates.append(stats((r/sd).clip(-6,6),axes,eig)[4:].mean(0))
    return np.mean(estimates,axis=0)


def design(streams):
    raw,grid,p = streams
    sd,axes,eig = basis()
    foundation = prior()
    code = tower.curve.codec()
    out = np.zeros((*p.shape[:2],2,3))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        ends,r = blocks(m,ok)
        if not len(ends):
            continue
        moments = stats((r/sd).clip(-6,6),axes,eig)
        cash = tower.physical(p[a:b].astype(float),code)
        near = cash[...,1]
        distal = cash[...,2]-cash[...,1]
        f = np.stack([((v/sd)@axes)/np.sqrt(eig) for v in (near,distal)],axis=1)
        memory = np.zeros_like(foundation)
        mass = 0.
        for first in range(0,len(ends),12):
            # The block beginning at this forecast time can see the just-settled return.
            tick = ends[first]
            stop = ends[first+12] if first+12<len(ends) else b-a
            if first:
                prev = moments[first-11:first+1]
                memory = .86*memory+prev.sum(0)
                mass = .86*mass+len(prev)
            co = (24*foundation+memory)/(24+mass)
            for j,(operator,source) in enumerate(((co[0],f),(.5*(co[0]-co[1]),f),(co[0]-foundation[0],f))):
                delta = np.einsum('tjk,sk->tsj',source[tick:stop],operator)*sd[None,:,None]
                # Integrated near and distal factor cash are denominated in the Y3 physical units.
                delta[...,0] *= code[5]/code[6]
                delta[...,1] += .5*(code[6]/code[5])*delta[...,0]
                out[a+tick:a+stop,:,:,j] = delta-delta.mean(1,keepdims=True)
    return out.reshape(*p.shape[:2],D)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


@lru_cache(maxsize=2)
def early(day):
    return moments(day)


def weights(history,k):
    ids = np.arange(D).reshape(2,3)
    w = np.zeros((3,D))
    for j in range(3):
        w[j,ids[k-1,j]]=.12
    return stages.regularize([early(4),early(5),*history],k-1,w,list(ids.T))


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
