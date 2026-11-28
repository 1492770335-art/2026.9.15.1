"""Learn which observed factor surprises anticipate subsequent forecast errors beyond today's issued curve."""
import sys
from functools import lru_cache
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_live_delayed_factor_exposure_v1 as live

ref,tower,rel,onset,stages = live.ref,live.tower,live.rel,live.onset,live.stages
strip = live.cross.base.peers.vintage.base.path.strip
REFERENCE = ref.OUT
TARGETS = (1,2)
ARMS = ('within_factor_response','outside_factor_response','agreeing_date_groups')
OUT = REFERENCE.parent/'dense_realized_factor_surprises_v1'
K = 7
WIDTH = 6*K


def read_p(day):
    p = ref.read_p(day)
    if 8<=day<16:
        p = p.copy()
        p[...,0] += tower.src.prior.base.ref.short_market_changes()[day][:,None]
    return p


def signals_at(p,move,ok):
    sd,axes,eig = live.basis()
    code = tower.curve.codec()
    curve = tower.physical(p.astype(float),code)
    ctrl = np.concatenate([((curve[...,k]/sd)@axes)/np.sqrt(eig) for k in range(3)],axis=1)
    t = np.arange(len(move))
    old = (t-5).clip(0)
    path = move.cumsum(0)
    gap = np.vstack((np.zeros(50),(~ok).cumsum(0)))
    usable = (gap[t+1]==gap[old])&(t[:,None]>=5)
    surprise = ((path[t]-path[old]-curve[old,:,0])/sd).clip(-6,6)*usable
    factor = (surprise@axes)/np.sqrt(eig)
    fast,mid,slow = [stages.moving(factor,k) for k in (3,15,55)]
    return np.concatenate((ctrl,fast,mid-fast,slow-mid),axis=1)


@lru_cache(maxsize=12)
def record(day):
    p = read_p(day)
    raw,grid,y = [onset.settled.load(day,k) for k in ('x','time','y')]
    pred = p[...,1:].reshape(-1,2).astype(float)
    real = y[...,1:].reshape(-1,2).astype(float)
    pred -= pred.mean(0)
    slope = ((pred*(real-real.mean(0))).mean(0)/(pred**2).mean(0)).clip(.25,3)
    sd,_,_ = live.basis()
    grams = []
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        t = np.arange(10+day%7,len(m)-60,7)
        if len(t)<5:
            continue
        x = signals_at(p[a:b],m,ok)[t]
        err = (y[a+t,:,1:]/slope-p[a+t,:,1:])/sd[None,:,None]
        row = np.column_stack((x,err.reshape(len(t),100)))
        row -= row.mean(0)
        grams.append(row.T@row/len(row))
    return np.mean(grams,axis=0)


def fit(rows):
    g = np.mean(rows,axis=0)
    n = 3*K
    transform = np.eye(WIDTH)[:,n:]
    ctrl = g[:n,:n]
    transform[:n] = -np.linalg.solve(ctrl+.1*np.diag(ctrl.diagonal().clip(1e-7)),g[:n,n:WIDTH])
    risk = transform.T@g[:WIDTH,:WIDTH]@transform
    diag = risk.diagonal().clip(1e-7)
    values,u = np.linalg.eigh(risk/np.sqrt(np.outer(diag,diag)))
    basis = transform@(u/np.sqrt(diag[:,None]*(values.clip(0)+4)))
    pay = basis.T@np.stack(rows)[:,:WIDTH,WIDTH:]
    mean = pay.mean(0)
    w = mean**3/(mean**2+3*pay.var(0)/len(rows)+1e-8)
    return basis@w


def train(end):
    rows = [record(d) for d in range(4,end)]
    return np.stack([fit(rows[i::2]) for i in (0,1)])


def signals(raw,grid,p,bank):
    out = np.zeros((*p.shape[:2],3,2))
    sd,axes,_ = live.basis()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        x = signals_at(p[a:b],m,ok)
        predictions = [(x@w).reshape(len(m),50,2) for w in bank]
        avg = .5*(predictions[0]+predictions[1])
        spanned = np.einsum('tsj,sk,nk->tnj',avg,axes,axes,optimize=True)
        shared = live.cross.base.peers.vintage.shared(*predictions)
        for i,z in enumerate((spanned,avg-spanned,shared)):
            out[a:b,:,i] = z*sd[None,:,None]
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
