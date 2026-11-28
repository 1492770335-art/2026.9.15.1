"""Replicate paid roll corrections across disjoint stock panels and two staggered settlement schedules."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_live_split_leg_prices_v1 as split

live,ref,tower,rel,onset,stages=split.live,split.ref,split.tower,split.rel,split.onset,split.stages
TARGETS=(0,1,2)
ARMS=('offset_settlements','both_schedules_agree','increment_from_recent_update')
STAGES=(*ref.model.STAGES,'staggered_forward_roll_prices')
OUT=ref.OUT.parent/'dense_staggered_forward_roll_prices_v1'
D=3
stage_streams=split.stage_streams


def phase(x,p,path,gaps,code,k,start,bank):
    h=(5,20,60)[k]
    out=np.zeros(x.shape[:2])
    for t in range(start,len(x),h):
        if t>=h:
            s=t-h
            valid=gaps[t+1]==gaps[s]
            realized=np.expm1((path[t]-path[s])*code[0]/code[6])*code[4+k]/code[0]
            values=np.column_stack((p[s,:,k],x[s],realized))
            for j,idx in enumerate(live.GROUPS):
                rows=values[idx[valid[idx]]]
                if len(rows)>=12:
                    v=rows-rows.mean(0)
                    bank[j]=.94*bank[j]+.06*(v.T@v)/len(rows)
        sl=slice(t,t+h)
        left,right=[x[sl]@live.exposures(mat) for mat in bank]
        out[sl]=split.consensus(left,right)
    return out


def design(streams):
    raw,grid,p=streams
    x=live.roll.design(streams)
    out=np.zeros((*p.shape[:2],D,3))
    bank=np.zeros((3,2,2,live.roll.D+2,live.roll.D+2))
    code=tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        path=m.cumsum(0)
        gaps=np.vstack((np.zeros(50),(~ok).cumsum(0)))
        for k,h in enumerate((5,20,60)):
            first,other=[phase(x[a:b],p[a:b],path,gaps,code,k,start,bank[k,j])
                         for j,start in enumerate((0,h//2))]
            # The incumbent already includes the first schedule for Y2. Isolate the information from the second.
            anchor=first if k==1 else np.zeros_like(first)
            clock=np.arange(len(m))%h
            extra=(other-first)*(clock>=h//2)[:,None]
            z=np.stack((other-anchor,split.consensus(first,other)-anchor,extra),axis=2)
            out[a:b,:,:,k]=z-z.mean(1,keepdims=True)
    return out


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
    return stages.regularize(history,k,np.zeros((D,D)),[np.array([j]) for j in range(D)])


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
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
