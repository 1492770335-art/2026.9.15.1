"""Carry morning updates in portfolios orthogonal to the three active stock forecasts."""
import sys
import experiment_dense_market_conditional_graph_risk_v1
import numpy as np
import torch
import experiment_dense_delayed_router_learning_v1 as online

morning = online.morning
ref,tower,rel,onset,stages = morning.ref,morning.tower,morning.rel,morning.onset,morning.stages
TARGETS = (2,)
ARMS = ('curve_neutral_update', 'live_risk_transfer', 'split_block_transfer')
OUT = morning.OUT.parent/'dense_neutral_morning_router_v1'
STAGES = (*morning.STAGES,'curve_neutral_live_covariance')
D = 3
stage_streams = morning.stage_streams


def neutral(z,q):
    out = np.empty(z.shape,dtype=float)
    path = morning.router.peers.vintage.base.path
    for a in range(0,len(q),180):
        sl = slice(a,a+180)
        inv,ctrl = path.hedge(q[sl],np.ones(q[sl].shape[:2],bool))
        out[sl] = path.residual(z[sl].astype(float),inv,ctrl)
    return out


def design(streams):
    raw,grid,z,p = streams
    out = np.zeros((*p.shape[:2],D))
    if not np.any(grid>=2401):
        return out
    z = neutral(z,p)
    grams = morning.observed(raw,grid,p,z)
    if grams[:,0,0].min()<500:
        return out
    g = grams.sum(0)
    w = online.solve(g)
    halves = np.stack([online.solve(v) for v in grams],axis=1)
    risk = g[3:,3:]/g[0,0]
    reg = 7*np.diag(risk.diagonal().clip(1e-9))
    for a,b in rel.fields.parent.sessions(grid):
        if grid[a]<2401:
            continue
        for lo in range(a,b,60):
            x = z[lo:min(lo+60,b)]
            if lo==a:
                transferred = w
            else:
                before = z[max(a,lo-240):lo].reshape(-1,len(w))
                current = before.T@before/len(before)
                transferred = np.linalg.solve(.5*(risk+current)+reg,(risk+reg)@w).clip(-.6,.6)
            out[lo:lo+len(x),:,0] = x@w
            out[lo:lo+len(x),:,1] = x@transferred
            pair = x@halves
            shared = morning.router.peers.vintage.shared(pair[...,0],pair[...,1])
            out[lo:lo+len(x),:,2] = shared-shared.mean(1,keepdims=True)
    return out


def weights(history,k):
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
