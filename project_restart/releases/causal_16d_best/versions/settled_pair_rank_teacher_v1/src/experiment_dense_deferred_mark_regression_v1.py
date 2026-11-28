"""Predict two late settlement innovations from the features available at the original forecast time."""
from functools import lru_cache
import json
import sys
import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_settlement_surface_dynamics_v1 as source
import experiment_dense_neural_rank_destinations_v1 as neural

ref,tower,onset,rel,stages=source.ref,source.tower,source.onset,source.rel,source.stages
stage_streams=source.stage_streams
TARGETS=(2,)
ARMS=('two_late_marks','outside_current_forecasts','confirmed_by_full_residual')
D=3
OUT=ref.OUT.parent/'dense_deferred_mark_regression_v1'
STAGES=(*ref.model.STAGES,'deferred_mark_regression')


def features(q,raw,cash):
    base=neural.context(q,raw).astype(float)
    t=np.arange(len(q))
    parts=[]
    for lag in (5,20,60):
        s=(t-lag).clip(0)
        change=cash-cash[s]
        change-=change.mean(1,keepdims=True)
        unit=np.sqrt(stages.moving(change*change,120)+.015)
        parts.append(np.tanh(change/unit))
    motion=np.stack(parts,axis=2)
    book=base[:,:,9:15]
    slow=stages.moving(book,40)
    levels=base[:,:,:3]
    x=np.concatenate((base[:,:,:15],motion,book-slow,levels*motion,levels**2,levels*base[:,:,15:]),axis=2)
    return x-x.mean(1,keepdims=True)


def realized(q,cash,t):
    marks=[cash[t+h+15]-cash[t+h]+q[t+h+15,:,0]-q[t+h,:,1] for h in (20,40)]
    full=cash[t+60]-cash[t]-q[t,:,2]
    return np.stack((*marks,full-marks[0]-marks[1]),axis=2)


@lru_cache(maxsize=12)
def gram(day):
    raw,grid,_,p=stage_streams(day,'rolling')
    code=tower.curve.codec()
    result=0.
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        t=np.arange(day%5,len(q)-60,5)
        valid=gap[t+61]==gap[t]
        valid&=(valid.sum(1,keepdims=True)>=25)
        x=features(q,raw[a:b],cash)[t]
        y=realized(q,cash,t)
        v=np.concatenate((x,y),axis=2)
        center=(v*valid[...,None]).sum(1,keepdims=True)/valid.sum(1,keepdims=True)[...,None].clip(1)
        z=(v-center)[valid]
        result+=z.T@z
    return result


def fit(end):
    g=np.stack([gram(d) for d in range(4,end)])
    risk=g[:,:-3,:-3].mean(0)
    val,vec=np.linalg.eigh(risk+.45*np.diag(risk.diagonal().clip(.001)))
    axes=vec/np.sqrt(val.clip(1e-6))
    gradients=axes.T@g[:,:-3,-3:]
    mu=gradients.mean(0)
    keep=mu**2/(mu**2+2*gradients.var(0)/len(g)+1e-9)
    return axes@(mu*keep)


def predictions(x,q,w):
    y=x@w
    marks=y[...,:2].sum(2)
    curves=q-q.mean(1,keepdims=True)
    xy=curves.transpose(0,2,1)@marks[...,None]
    gram=curves.transpose(0,2,1)@curves
    free=marks-(curves@np.linalg.solve(gram+.005*np.eye(3),xy))[...,0]
    full=marks+y[...,2]
    confirm=np.sign(marks)*np.minimum(abs(marks),abs(full))*(marks*full>0.)
    return np.stack((marks,free,confirm-confirm.mean(1,keepdims=True)),axis=2)


def design(streams):
    raw,grid,end,p=streams
    w=np.load(OUT/f'regression_{end}.npy')
    code=tower.curve.codec()
    out=np.zeros((*p.shape[:2],D))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        out[a:b]=predictions(features(q,raw[a:b],m.cumsum(0)),q,w)
    return out


def diagnostics():
    rows=[]
    for start,end in ((8,12),(12,16)):
        w=np.load(OUT/f'regression_{start}.npy')
        g=sum(gram(i) for i in range(start,end))
        model_cov=w.T@g[:-3,:-3]@w
        cross=w.T@g[:-3,-3:]
        label_cov=g[-3:,-3:]
        corr=cross.diagonal()/np.sqrt(model_cov.diagonal()*label_cov.diagonal()).clip(1e-9)
        summed=cross[:2,:2].sum()/np.sqrt(model_cov[:2,:2].sum()*label_cov[:2,:2].sum())
        opposing=cross[:2,2].sum()/np.sqrt(model_cov[:2,:2].sum()*label_cov[2,2])
        rows.append(dict(days=[start+1,end],parts=corr.tolist(),joint_marks=summed,remaining_vs_mark_prediction=opposing))
    return rows


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def weights(history,k):
    return stages.regularize(history,0,np.zeros((3,D)),[np.array([i]) for i in range(D)])


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    gram.cache_clear()
    for end in (6,8,12,16):
        np.save(OUT/f'regression_{end}.npy',fit(end))
    stages.early.run_rolling(sys.modules[__name__])
    rows=diagnostics()
    (OUT/'component_skill.json').write_text(json.dumps(rows,indent=2))
    print(rows,flush=True)


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
