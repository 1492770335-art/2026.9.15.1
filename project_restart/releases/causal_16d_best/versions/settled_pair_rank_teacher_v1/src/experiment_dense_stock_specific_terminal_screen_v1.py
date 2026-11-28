"""Screen all raw fields for the final twenty ticks with stock-specific, date-shrunk coefficients."""
from functools import lru_cache
import json
import sys

import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_signed_mark_gates_v1 as parent

ref,tower,onset,rel,stages=parent.ref,parent.tower,parent.onset,parent.rel,parent.stages
stage_streams=parent.stage_streams
TARGETS=(2,)
ARMS=('common_fields','stock_specific_fields','common_and_stock_specific')
D=3
OUT=ref.OUT.parent/'dense_stock_specific_terminal_screen_v1'
STAGES=(*ref.model.STAGES,'stock_specific_terminal_screen')


def neutral(x,curve):
    c=curve-curve.mean(1,keepdims=True)
    x=x-x.mean(1,keepdims=True)
    tr=c.transpose(0,2,1)
    return x-c@np.linalg.solve(tr@c+1e-6*np.eye(3),tr@x)


def chunks(streams,training):
    raw,grid,_,p=streams
    code=tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        levels=np.tanh(.65*np.arcsinh(raw[a:b].astype(np.float32)))
        t=np.arange(60,len(q)-60,8) if training else np.arange(len(q))
        for lo in range(0,len(t),192):
            idx=t[lo:lo+192]
            if not len(idx):
                continue
            # Levels use the contemporaneous cross section. Changes compare a recent
            # four-snapshot average with the same stock's preceding history.
            def panel(lag):
                return levels[(idx-lag).clip(0)]
            cur=panel(0)
            fast=(cur+panel(2)+panel(5)+panel(9))*.25
            slow=(panel(16)+panel(28)+panel(40)+panel(55))*.25
            features=neutral(np.concatenate((cur,fast-slow),axis=-1).astype(float),q[idx])
            yield a+idx,idx,features,q[idx],m,ok


@lru_cache(maxsize=12)
def summaries(day):
    streams=stage_streams(day,'rolling')
    var=np.zeros((50,200))
    cov=np.zeros_like(var)
    yy=np.zeros(50)
    for _,t,x,q,m,ok in chunks(streams,True):
        pos=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        good=gap[t+61]==gap[t]
        good&=good.sum(1,keepdims=True)>=25
        y=pos[t+60]-pos[t+40]
        y-=(y*good).sum(1,keepdims=True)/good.sum(1,keepdims=True).clip(1)
        y*=good
        var+=np.einsum('tsf,tsf,ts->sf',x,x,good)
        cov+=np.einsum('tsf,ts->sf',x,y)
        yy+=(y*y).sum(0)
    return var,cov,yy


def fit(end):
    days=[summaries(d) for d in range(4,end)]
    v,c,y=[np.stack(col) for col in zip(*days)]
    rho=c/np.sqrt(v*y[...,None]).clip(.0001)
    vr=v.mean(0)
    pooled=c.sum(1)/np.sqrt(v.sum(1)*y.sum(1,keepdims=True)).clip(.0001)
    def stable(x):
        avg=x.mean(0)
        return avg**3/(avg**2+3*x.var(0)/len(x)+.000025)
    common=stable(pooled)
    individual=stable(rho-pooled[:,None])
    def sparse(x):
        # Permit at most one representation of any given raw field per portfolio.
        level,change=np.split(x,2,axis=-1)
        better=abs(level)>=abs(change)
        result=x*np.concatenate((better,~better),axis=-1)
        cutoff=np.sort(abs(result),axis=-1)[...,-8,None]
        return result*(abs(result)>=cutoff)
    a=sparse(common)*np.sqrt(y.sum(1).mean()/vr.sum(0).clip(.01))
    b=sparse(individual)*np.sqrt(y.mean(0)[:,None]/vr.clip(.01))
    np.savez(OUT/f'bank_{end}.npz',common=a,individual=b)


def design(streams):
    *_,end,p=streams
    with np.load(OUT/f'bank_{end}.npz') as f:
        common,local=f['common'],f['individual']
    out=np.zeros((*p.shape[:2],D))
    for t,_,x,q,*_ in chunks(streams,False):
        broad=x@common
        specific=np.einsum('tsf,sf->ts',x,local)
        out[t]=neutral(np.stack((broad,specific,broad+specific),axis=2),q)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


weights=parent.gru.weights


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    summaries.cache_clear()
    for end in (6,8,12):
        fit(end)
    stages.early.run_rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        fit(16)
    rows=[]
    for end in (8,12):
        with np.load(OUT/f'bank_{end}.npz') as f:
            a,b=f['common'],f['individual']
        variance,cov,yy=[np.stack(col) for col in zip(*(summaries(d) for d in range(end,end+4)))]
        rho=cov/np.sqrt(variance*yy[...,None]).clip(.0001)
        ids=np.flatnonzero(a)
        pooled=cov.sum(1)/np.sqrt(variance.sum(1)*yy.sum(1,keepdims=True)).clip(.0001)
        idx=np.where(b!=0)
        rows.append(dict(fit_days=end,eval_days=[end+1,end+4],common_ids=ids.tolist(),
                         common_signed_corr=float((pooled[:,ids]*np.sign(a[ids])).mean()),
                         stock_signed_corr=float((rho[:,idx[0],idx[1]]*np.sign(b[idx])).mean())))
    (OUT/'screen_transfer.json').write_text(json.dumps(rows,indent=2))


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
