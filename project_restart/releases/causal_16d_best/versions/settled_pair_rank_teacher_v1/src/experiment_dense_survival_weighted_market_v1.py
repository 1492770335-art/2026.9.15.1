"""Separate recent market drift from the incremental timing of asynchronous stock updates."""
from functools import lru_cache
import json
import sys
import numpy as np
import torch
from scipy.signal import lfilter

from experiment_dense_market_conditional_graph_risk_v1 import event,onset,rel,strip
import experiment_dense_witnessed_pending_returns_v1 as prior

ref,REFERENCE,read_p=prior.ref,prior.REFERENCE,prior.read_p
OUT=REFERENCE.parent/'dense_survival_weighted_market_v1'
TARGETS=(1,2)
ARMS=('stationary_clock_adjustment','normalized_clock_duration','confirmed_clock_deviation')
W=60


def clock(m,ok):
    t=np.arange(len(m))[:,None];change=(abs(m)>.003)&ok
    last=np.maximum.accumulate(np.where(change|~ok,t,0),axis=0)
    return (t-last).clip(0,W),np.where(change,m,0.)


@lru_cache(maxsize=16)
def record(d):
    raw,grid=[onset.settled.load(d,k) for k in ('x','time')]
    hist=np.zeros((2,W+1));groups=prior.base.split()
    for a,b,m,ok in event.sessions(raw,grid):
        age,_=clock(m,ok)
        for k,ids in enumerate(groups):
            x=age[:,ids];hist[k]+=np.bincount(x[ok[:,ids]],minlength=W+1)
    return hist


def train(end):
    hist=sum(record(d) for d in range(end))
    survival=np.flip(np.cumsum(hist[:,::-1],axis=1),axis=1)[:,1:]/hist.sum(1,keepdims=True)
    return np.r_[prior.base.train(end),survival.ravel()]


def components(m,ok,bank):
    groups=bank[:50].astype(int).reshape(2,25);survival=bank[64:].reshape(2,W)
    age,move=clock(m,ok);t=np.arange(len(m))[:,None]
    g,observed=prior.base.intervals(m,ok,groups)
    means=move[:,groups].mean(2);paths=means.cumsum(0)
    fixed=np.zeros_like(observed);norm=np.zeros_like(observed);confirm=np.zeros_like(observed)
    for k,ids in enumerate(groups):
        source=means[:,1-k].copy()
        source[0]=0. # The observed session begins with no outstanding increments.
        fixed[:,k]=lfilter(survival[k],[1.],source)
        path=paths[:,1-k]
        unpaid=path[:,None]-path[(t-age[:,ids])]
        duration=(age[:,ids]*ok[:,ids]).sum(1)/ok[:,ids].sum(1).clip(1)
        norm[:,k]=observed[:,k]*((survival[k].sum()+3)/(duration+3)).clip(.5,2.)
        subs=[]
        for ix in (slice(0,None,2),slice(1,None,2)):
            mask=ok[:,ids[ix]]
            s=(unpaid[:,ix]*mask).sum(1)/mask.sum(1).clip(1)
            subs.append(s-fixed[:,k])
        a,b=subs
        confirm[:,k]=fixed[:,k]+np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
    out=np.zeros((len(m),4))
    running=320*bank[50:64].reshape(2,7)
    for lo in range(0,len(m),80):
        hi=min(lo+80,len(m));beta=prior.base.measure(running)[2].clip(-2,2)
        for k,v in enumerate((observed,fixed,norm,confirm)):
            out[lo:hi,k]=(v[lo:hi]*beta).mean(1)
        running=.9*running+g[lo:hi].sum(0)
    return out


def signals(raw,grid,p,bank):
    out=np.zeros((*p.shape[:2],3,2))
    for a,b,m,ok in event.sessions(raw,grid):
        z=components(m,ok,bank)
        out[a:b]=(z[:,1:]-z[:,:1])[:,None,:,None]
    return out


def audit():
    report={}
    for end in (8,12):
        bank=train(end)
        fit=[];test=[]
        for d in range(4,end+4):
            raw,grid=[onset.settled.load(d,k) for k in ('x','time')]
            p=read_p(d);rows=[]
            for a,b,m,ok in event.sessions(raw,grid):
                t=np.arange(100+d%5,b-a-60,5)
                z=components(m,ok,bank)[t];path=m.mean(1).cumsum()
                legs=[path[t+h]-path[t+l] for l,h in ((0,5),(5,20),(20,60))]
                rows.append(np.column_stack((p[a+t].mean(1),z[:,1],z[:,0]-z[:,1],*legs)))
            (fit if d<end else test).append(np.concatenate(rows))
        def estimate(rows):
            x=np.concatenate(rows);return np.linalg.solve(x[:,:3].T@x[:,:3]+.01*np.diag((x[:,:3]**2).sum(0)),x[:,:3].T@x[:,3:5])
        w=estimate(fit)
        x=np.concatenate(test);err=x[:,3:5]-x[:,:3]@w
        cor=np.corrcoef(np.column_stack((err,x[:,5:])).T)
        report[end+1]=dict(stationary_and_timing_correlation=float(cor[0,1]),
                           stationary_vs_future=cor[0,2:].tolist(),timing_vs_future=cor[1,2:].tolist(),
                           observed_vs_stationary=float(np.corrcoef(x[:,3]+x[:,4],x[:,3])[0,1]))
    (OUT/'timing_attribution.json').write_text(json.dumps(report,indent=2))


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
    audit()
