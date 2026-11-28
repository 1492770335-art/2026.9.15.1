"""Compare two historical roll returns that refer to the same as-yet-unpaid five-tick interval."""
import sys
from functools import lru_cache
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_distilled_quote_successors_v1 as base

ref,tower,rel,onset,stages=base.ref,base.tower,base.rel,base.onset,base.stages
TARGETS=(0,1,2)
ARMS=('quoted_roll','cash_roll','two_maturities_agree')
STAGES=(*ref.model.STAGES,'paired_forward_rolls')
OUT=ref.OUT.parent/'dense_paired_forward_rolls_v1'
D=6
stage_streams=base.stage_streams


def roll(q,path,gaps,t,forward,h,index):
    source=t+forward-h
    s=source.clip(0)
    end=(source+5).clip(0,len(q)-1)
    valid=(source>=0)[:,None]&(gaps[t+1]==gaps[s])
    revision=q[end,:,index]-q[s,:,index]
    cash=path[end]-path[s]
    return (revision+q[s,:,0])*valid,(revision+cash)*valid,valid


def design(streams):
    raw,grid,p=streams
    code=tower.curve.codec()
    out=np.zeros((*p.shape[:2],D,3))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        path=m.cumsum(0)
        gaps=np.vstack((np.zeros(50),(~ok).cumsum(0)))
        t=np.arange(len(q))
        for k,periods in enumerate(((0,),range(0,20,5),range(20,60,5))):
            estimates=np.zeros((len(q),50,D))
            for h in periods:
                old,paid,valid=roll(q,path,gaps,t,h,60,2)
                if h<20:
                    other,pay2,v2=roll(q,path,gaps,t,h,20,1)
                    valid=valid&v2
                else:
                    # Use the earlier 60-tick quote and a 20-tick quote from the same origin
                    # to form a separate slope for its deferred forty-tick section.
                    s=(t+h-60).clip(0)
                    other=(q[s,:,2]-q[s,:,1])/8
                    pay2=other
                anchor=q[...,0] if h==0 else (q[...,1]-q[...,0])/3 if h<20 else (q[...,2]-q[...,1])/8
                first,second=old-anchor,other-anchor
                left,right=paid-anchor,pay2-anchor
                same=lambda x,y: np.sign(x)*np.minimum(abs(x),abs(y))*(x*y>0)
                pairs=np.stack((first,left,same(first,second),second,right,same(left,right)),axis=2)
                center=(pairs*valid[...,None]).sum(1,keepdims=True)/valid.sum(1)[:,None,None].clip(1)
                estimates+=(pairs-center)*valid[...,None]
            own=q[...,k]-q[...,k].mean(1,keepdims=True)
            estimates-=own[...,None]*(own[...,None]*estimates).sum(1,keepdims=True)/((own**2).sum(1)[:,None,None]+1e-8)
            out[a:b,:,:,k]=np.exp(q[...,k,None]*code[0]/code[6])*np.expm1(estimates.clip(-12,12)*code[0]/code[6])*code[4+k]/code[0]
    return out


@lru_cache(maxsize=2)
def initial(day):
    return moments(day)


def moments(day):
    streams=stage_streams(day,'rolling')
    x=design(streams)
    p=streams[-1].copy()
    if 8<=day<16:
        p[...,0]+=tower.src.prior.base.ref.short_market_changes()[day][:,None]
    y=onset.settled.load(day,'y')
    rows=[]
    for k in TARGETS:
        v=np.column_stack((np.ones(p.shape[0]*50),p[...,k].ravel(),y[...,k].ravel(),x[...,k].reshape(-1,D)))
        rows.append(v.T@v)
    return np.stack(rows)


def weights(history,k):
    cols=[np.arange(j,D,3) for j in range(3)]
    return stages.regularize([initial(4),initial(5),*history],k,np.zeros((3,D)),cols)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    initial.cache_clear()
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    x=design(streams)
    for k in TARGETS:
        if np.any(w[:,k]):
            p[...,k]+=(x[...,k]@w[:,k]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
