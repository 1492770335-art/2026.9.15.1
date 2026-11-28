"""Use settled returns from the morning to tune only the afternoon's cross-sectional router."""
import sys
import experiment_dense_market_conditional_graph_risk_v1
import numpy as np
import torch
import experiment_dense_crossday_router_derivatives_v1 as router
import audit_dense_router_gradient_date_transfer_v1 as audit

ref,tower,rel,onset,stages = router.ref,router.tower,router.rel,router.onset,router.stages
TARGETS = (2,)
ARMS = ('morning_fit','split_morning_confirmation','intraday_replication')
OUT = router.OUT.parent/'dense_morning_relative_router_v1'
STAGES = (*router.STAGES, 'morning_settled_router')
D = 3


def stage_streams(day,kind):
    z,p = router.stage_streams(day,kind)
    grid = onset.settled.load(day,'time')[:len(p)]
    raw = onset.settled.load(day,'x')[:len(p)]
    return [raw,grid,z,p]


def observed(raw,grid,p,z):
    n = len(p)
    code = tower.curve.codec()
    g = np.zeros((2,39,39))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        # The afternoon can only use 60-tick outcomes that finished before the morning close.
        t = np.flatnonzero(grid[a:b]<2401)[:-60]
        if not len(t):
            continue
        path = m.cumsum(0)
        cash = path[t+60]-path[t]
        ends = np.vstack((np.zeros(50),(~ok).cumsum(0)))
        good = ends[t+61]==ends[t]
        label = code[3]+code[6]*np.expm1(code[0]*cash/code[6])/code[0]
        for j in (0,1):
            keep = good&((grid[a+t]//120%2)==j)[:,None]
            if keep.any():
                g[j] += audit.gram(label[keep],p[a+t,:,2][keep],z[a+t][keep])
    return g


def design(streams):
    raw,grid,derivatives,p = streams
    after = grid>=2401
    out = np.zeros((*p.shape[:2],D))
    if not after.any():
        return out
    z = derivatives.astype(float)-derivatives.mean(1,keepdims=True,dtype=float)
    grams = observed(raw,grid,p,z)
    if grams[:,0,0].min()<500:
        return out
    overall = audit.fit(grams.sum(0))
    left,right = [audit.fit(g) for g in grams]
    steady = router.peers.vintage.shared(left,right)
    predicted = z[after]@np.column_stack((overall,steady,left,right))
    out[after,:,:2] = predicted[:,:,:2]
    confirmed = router.peers.vintage.shared(predicted[:,:,2],predicted[:,:,3])
    out[after,:,2] = confirmed-confirmed.mean(1,keepdims=True)
    return out


def weights(history,k):
    # One fixed strength for every validation fold and test day.
    return .5*np.eye(D)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    p[...,2:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
