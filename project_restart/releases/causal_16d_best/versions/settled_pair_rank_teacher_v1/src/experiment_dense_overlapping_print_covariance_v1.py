"""Estimate common covariance and directional catch-up from overlapping stock-price intervals."""
from functools import lru_cache
import sys
import numpy as np
import torch

from experiment_dense_market_conditional_graph_risk_v1 import event,onset,rel,strip
import prepare_dense_replica_release_reference_v1 as ref

REFERENCE=ref.OUT
OUT=REFERENCE.parent/'dense_overlapping_print_covariance_v1'
read_p=ref.read_with_short_market
TARGETS=(1,2)
ARMS=('delayed_common_covariance','directional_price_quotes','pending_price_catchup')
BLOCK=80


@lru_cache(maxsize=1)
def split():
    # Form equally sized fast and slow groups before evaluating any later date.
    rate=np.zeros(50);mass=np.zeros(50)
    for d in range(4):
        raw,grid=[onset.settled.load(d,k) for k in ('x','time')]
        for a,b,m,ok in event.sessions(raw,grid):
            rate+=((abs(m)>.003)&ok).sum(0);mass+=ok.sum(0)
    return np.argsort(rate/mass).reshape(2,25)


def intervals(m,ok,groups):
    t=np.arange(len(m))[:,None]
    changed=(abs(m)>.003)&ok
    last=np.maximum.accumulate(np.where(changed|~ok,t,0),axis=0)
    before=np.vstack((last[:1],last[:-1]))
    before=np.maximum(before,t-60)
    clean=np.where(changed,m,0.)
    means=clean[:,groups].mean(2)
    paths=means.cumsum(0)
    out=np.zeros((len(m),2,7))
    pending=np.zeros((len(m),2))
    for k,ids in enumerate(groups):
        ids=np.asarray(ids)
        # A return ending now overlaps all opposite-panel returns ending after its previous print.
        other=paths[:,1-k]
        backlog=other[:,None]-other[before[:,ids]]
        prev=backlog-means[:,1-k,None]
        good=changed[:,ids]&(t>0)
        out[:,k]=np.stack((means[:,k]*means[:,1-k],(clean[:,ids]*prev*good).mean(1),
                           (prev**2*good).mean(1),(clean[:,ids]**2).mean(1),
                           means[:,k]**2,means[:,1-k]**2,good.mean(1)),axis=1)
        # Unpaid part after all price changes at this tick have already been observed.
        live=other[:,None]-other[np.maximum(last[:,ids],t-60)]
        pending[:,k]=(live*ok[:,ids]).sum(1)/ok[:,ids].sum(1).clip(1)
    return out,pending


@lru_cache(maxsize=16)
def history(d):
    raw,grid=[onset.settled.load(d,k) for k in ('x','time')]
    total=np.zeros((2,7));n=0
    for a,b,m,ok in event.sessions(raw,grid):
        g,_=intervals(m,ok,split())
        total+=g.sum(0);n+=len(g)
    return total/n


def measure(g):
    denom=np.sqrt(g[:,4]*g[:,5]).clip(1e-8)
    sync=g[:,0]/denom
    delayed=g[:,1]/denom
    catchup=g[:,1]/(g[:,2]+.02*g[:,3]).clip(1e-8)
    return sync,delayed,catchup


def train(end):
    return np.r_[split().ravel(),np.mean([history(d) for d in range(end)],axis=0).ravel()]


def signals(raw,grid,p,bank):
    groups=bank[:50].astype(int).reshape(2,25);prior=bank[50:].reshape(2,7)
    _,initial,base=measure(prior)
    out=np.zeros((*p.shape[:2],3,2))
    for a,b,m,ok in event.sessions(raw,grid):
        g,pending=intervals(m,ok,groups)
        running=320*prior
        q=p[a:b,:,1:].astype(float)
        panel=q[:,groups].mean(2)
        common=panel.mean(1)
        for lo in range(0,b-a,BLOCK):
            hi=min(lo+BLOCK,b-a)
            sync,delayed,catchup=measure(running)
            change=delayed-initial
            z=np.tanh(change.sum())*common[lo:hi]
            tilt=.5*np.tanh(change[1]-change[0])*(panel[lo:hi,0]-panel[lo:hi,1])
            cash=(pending[lo:hi]*catchup.clip(-2,2)).mean(1)
            out[a+lo:a+hi,:,0]=z[:,None]
            out[a+lo:a+hi,:,1]=tilt[:,None]
            out[a+lo:a+hi,:,2]=cash[:,None,None]
            running=.90*running+g[lo:hi].sum(0)
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
