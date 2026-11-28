"""Price outstanding market moves using two independent witnesses and horizon-specific print outcomes."""
from functools import lru_cache
import sys
import numpy as np
import torch

import experiment_dense_overlapping_print_covariance_v1 as base
import prepare_dense_overlapping_print_reference_v1 as ref

event,onset,rel,strip=base.event,base.onset,base.rel,base.strip
REFERENCE=ref.OUT
OUT=REFERENCE.parent/'dense_witnessed_pending_returns_v1'
ARMS=('witnessed_market_increment','first_print_allocation','lasting_relative_allocation')
TARGETS=(1,2)
H=(20,60)


def read_p(day):
    p=ref.read_p(day)
    if 8<=day<16:
        p=p.copy();p[...,0]+=base.ref.short_market_changes()[day][:,None]
    return p


def positions(m,ok,groups):
    t=np.arange(len(m))[:,None]
    changed=(abs(m)>.003)&ok
    last=np.maximum.accumulate(np.where(changed|~ok,t,0),axis=0)
    since=t-last
    age=np.searchsorted((1,4,12,32),since)
    start=np.maximum(last,t-60)
    pending=np.zeros((len(m),50,2))
    for k,ids in enumerate(groups):
        other=groups[1-k]
        for s in (0,1):
            path=m[:,other[s::2]].mean(1).cumsum()
            pending[:,ids,s]=path[:,None]-path[start[:,ids]]
    return changed,age,pending


@lru_cache(maxsize=16)
def records(day):
    raw,grid=[onset.settled.load(day,k) for k in ('x','time')]
    groups=base.split()
    g=np.zeros((2,2,5,7))
    for a,b,m,ok in event.sessions(raw,grid):
        change,age,pending=positions(m,ok,groups)
        path=m.cumsum(0)
        miss=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        length=len(m)
        nxt=np.minimum.accumulate(np.where(change,np.arange(length)[:,None],length)[::-1],axis=0)[::-1]
        for j,h in enumerate(H):
            t=np.arange(40+day%4,length-h,4)
            first=nxt[t+1];next_move=m[first.clip(max=length-1),np.arange(50)]
            first_move=next_move*(first<=t[:,None]+h)
            total=path[t+h]-path[t]
            valid=miss[t+h+1]==miss[t]
            for k,ids in enumerate(groups):
                x=pending[t][:,ids]
                z=x.mean(2)
                # Removing the opposite group's future move isolates the stock-specific payoff.
                opposite=total[:,groups[1-k]].mean(1,keepdims=True)
                obs=np.stack((np.ones_like(z),z*z,x[...,0]*x[...,1],z*first_move[:,ids],
                              z*(total[:,ids]-opposite),(first[:,ids]<=t[:,None]+h).astype(float),
                              z*total[:,ids]),axis=2)
                for c in range(5):
                    g[j,k,c]+=obs[(age[t][:,ids]==c)&valid[:,ids]].sum(0)
    return g


def train(end):
    prior=np.sum([records(day) for day in range(end)],axis=0)
    # Regularise rare long silent spells towards the pooled relationship.
    rates=prior/prior[...,:1].clip(1)
    pooled=prior.sum(2,keepdims=True)
    rates=(prior+400*pooled/pooled[...,:1].clip(1))/(prior[...,:1]+400)
    return np.r_[base.train(end),rates.ravel()]


def signals(raw,grid,p,bank):
    groups=bank[:50].astype(int).reshape(2,25)
    prior=bank[50:64].reshape(2,7)
    rates=bank[64:].reshape(2,2,5,7)
    out=np.zeros((*p.shape[:2],3,2))
    for a,b,m,ok in event.sessions(raw,grid):
        _,age,pend=positions(m,ok,groups)
        g,old_pending=base.intervals(m,ok,groups)
        running=320*prior
        for lo in range(0,b-a,base.BLOCK):
            hi=min(lo+base.BLOCK,b-a)
            catch=base.measure(running)[2].clip(-2,2)
            original=(old_pending[lo:hi]*catch).mean(1)
            for j in range(2):
                pred=np.zeros((hi-lo,50,3))
                for k,ids in enumerate(groups):
                    obs=rates[j,k][age[lo:hi][:,ids]]
                    x=pend[lo:hi][:,ids]
                    agree=x[...,0]*x[...,1]>0
                    signal=x.mean(2)
                    noise=(obs[...,1]-obs[...,2]).clip(1e-7)
                    reliability=(obs[...,2]/obs[...,1].clip(1e-7)).clip(0,1)
                    prior_signal=reliability*signal
                    # Large disagreement points to a noisier observation of the pending factor.
                    surprise=(x[...,0]-x[...,1])**2/(4*noise)
                    posterior=prior_signal/(.8+.2*surprise.clip(0,6))
                    denom=(obs[...,2].clip(0)+.45*noise).clip(1e-6)
                    pred[:,ids,0]=np.where(agree,posterior,0)*catch[k]
                    pred[:,ids,1]=posterior*(obs[...,3]/denom).clip(-2,2)
                    pred[:,ids,2]=posterior*(obs[...,4]/denom).clip(-2,2)
                pred*=ok[lo:hi,:,None]
                common=pred.mean(1)
                out[a+lo:a+hi,:,0,j]=(common[:,0]-original)[:,None]
                out[a+lo:a+hi,:,1,j]=pred[:,:,1]-common[:,1,None]
                out[a+lo:a+hi,:,2,j]=pred[:,:,2]-common[:,2,None]
            running=.90*running+g[lo:hi].sum(0)
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
