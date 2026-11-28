"""Update the stock-relative neural routing coefficients after each block of settled 60-tick payoffs."""
import sys
import experiment_dense_market_conditional_graph_risk_v1
import numpy as np
import torch
import experiment_dense_morning_relative_router_v1 as morning

ref,tower,rel,onset,stages = morning.ref,morning.tower,morning.rel,morning.onset,morning.stages
TARGETS = (2,)
ARMS = ('session_history','recent_blocks','replicated_stock_panels')
OUT = morning.OUT.parent/'dense_delayed_router_learning_v1'
STAGES = (*morning.router.STAGES,'intraday_delayed_edge_learning')
D = 3
GROUPS = np.random.default_rng(77121).permutation(50).reshape(2,25)
stage_streams = morning.stage_streams


def solve(g):
    if g[0,0]<350:
        return np.zeros(len(g)-3)
    n = g[0,0]
    cov = g[1:,1:]/n-np.outer(g[0,1:],g[0,1:])/n**2
    slope = np.clip(cov[0,1]/max(cov[0,0],1e-6),.25,3)
    rhs = cov[2:,1]/slope-cov[2:,0]
    risk = cov[2:,2:]
    return np.linalg.solve(risk+7*np.diag(risk.diagonal().clip(1e-9)),rhs).clip(-.6,.6)


def design(streams):
    raw,grid,derivatives,p = streams
    z = derivatives.astype(float)-derivatives.mean(1,keepdims=True,dtype=float)
    out = np.zeros((*p.shape[:2],D))
    code = tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        path = m.cumsum(0)
        gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
        full = np.zeros((39,39))
        recent = np.zeros((2,39,39))
        for now in range(120,b-a,60):
            old = np.arange(now-120,now-60)
            # The endpoint of the newest return used here precedes the forecast by one tick.
            good = gaps[old+61]==gaps[old]
            cash = path[old+60]-path[old]
            y = code[3]+code[6]*np.expm1(code[0]*cash/code[6])/code[0]
            recent *= .78
            for k,ids in enumerate(GROUPS):
                mask = good[:,ids]
                if not mask.any():
                    continue
                g = morning.audit.gram(y[:,ids][mask],p[a+old,:,2][:,ids][mask],z[a+old][:,ids][mask])
                full += g
                recent[k] += g
            section = slice(a+now,min(a+now+60,b))
            x = z[section]
            out[section,:,:2] = x@np.column_stack((solve(full),solve(recent.sum(0))))
            u,v = [x@solve(g) for g in recent]
            confirmed = morning.router.peers.vintage.shared(u,v)
            out[section,:,2] = confirmed-confirmed.mean(1,keepdims=True)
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
