"""Reprice the historical roll features from nonoverlapping returns paid earlier in the current trading day."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_retimed_forward_roll_v1 as roll

ref,tower,rel,onset,stages=roll.ref,roll.tower,roll.rel,roll.onset,roll.stages
TARGETS=(1,2)
ARMS=('pooled_paid_returns','held_out_names','replicated_price')
STAGES=(*ref.model.STAGES,'live_forward_roll_prices')
OUT=ref.OUT.parent/'dense_live_forward_roll_prices_v1'
D=3
GROUPS=np.random.default_rng(81721).permutation(50).reshape(2,25)
stage_streams=roll.stage_streams


def exposures(gram):
    # First column is the incumbent and the last column is the realized payoff.
    anchor=gram[0,0]+.025
    base_slope=np.clip((gram[0,-1]+.025)/anchor,.35,2.5)
    risk=gram[1:-1,1:-1]-np.outer(gram[1:-1,0],gram[0,1:-1])/anchor
    gradient=gram[1:-1,-1]/base_slope-gram[1:-1,0]
    return np.linalg.solve(risk+2*np.diag(risk.diagonal().clip(.004)),gradient).clip(-.4,.4)


def design(streams):
    raw,grid,p=streams
    x=roll.design(streams)
    out=np.zeros((*p.shape[:2],D,2))
    code=tower.curve.codec()
    bank=np.zeros((2,2,roll.D+2,roll.D+2))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        path=m.cumsum(0)
        gaps=np.vstack((np.zeros(50),(~ok).cumsum(0)))
        for j,k in enumerate(TARGETS):
            h=(20,60)[j]
            for t in range(0,len(m),h):
                if t>=h:
                    s=t-h
                    valid=gaps[t+1]==gaps[s]
                    realized=np.expm1((path[t]-path[s])*code[0]/code[6])*code[4+k]/code[0]
                    v=np.column_stack((p[a+s,:,k],x[a+s],realized))
                    for half,idx in enumerate(GROUPS):
                        z=v[idx[valid[idx]]]
                        if len(z)>=12:
                            z=z-z.mean(0)
                            bank[j,half]=.94*bank[j,half]+.06*(z.T@z)/len(z)
                both=exposures(bank[j].mean(0))
                slopes=[exposures(g) for g in bank[j]]
                sl=slice(a+t,min(a+t+h,b))
                pooled=x[sl]@both
                v1,v2=[x[sl]@w for w in slopes]
                external=v1.copy()
                external[:,GROUPS[0]]=v2[:,GROUPS[0]]
                same=np.sign(v1)*np.minimum(abs(v1),abs(v2))*(v1*v2>0)
                vals=np.stack((pooled,external,same),axis=2)
                out[sl,:,:,j]=vals-vals.mean(1,keepdims=True)
    return out


def moments(day):
    streams=stage_streams(day,'rolling')
    x=design(streams)
    y=onset.settled.load(day,'y')
    p=streams[-1]
    rows=[]
    for j,k in enumerate(TARGETS):
        v=np.column_stack((np.ones(p.shape[0]*50),p[...,k].ravel(),y[...,k].ravel(),x[...,j].reshape(-1,D)))
        rows.append(v.T@v)
    return np.stack(rows)


def weights(history,k):
    return stages.regularize(history,TARGETS.index(k),np.zeros((D,D)),[np.array([j]) for j in range(D)])


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    x=design(streams)
    for j,k in enumerate(TARGETS):
        if np.any(w[:,j]):
            p[...,k]+=(x[...,j]@w[:,j]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
