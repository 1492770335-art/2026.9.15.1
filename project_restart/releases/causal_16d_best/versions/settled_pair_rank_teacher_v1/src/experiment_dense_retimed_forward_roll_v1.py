"""Transfer distal-curve roll estimates to the near horizon and test a hedge against competing cash exposure."""
from functools import lru_cache
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_paired_forward_rolls_v1 as base

ref,tower,rel,onset,stages=base.ref,base.tower,base.rel,base.onset,base.stages
TARGETS=(1,2)
ARMS=('retimed_roll','neutral_to_all_forecasts','other_payoff_hedged')
STAGES=(*ref.model.STAGES,'retimed_forward_roll')
OUT=ref.OUT.parent/'dense_retimed_forward_roll_v1'
D=10
stage_streams=base.stage_streams


def design(streams):
    raw,grid,p=streams
    out=np.zeros((*p.shape[:2],D))
    code=tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        path=m.cumsum(0)
        gaps=np.vstack((np.zeros(50),(~ok).cumsum(0)))
        t=np.arange(len(q))
        v=np.zeros((len(t),50,5))
        for h in range(20,60,5):
            old,paid,valid=base.roll(q,path,gaps,t,h,60,2)
            s=(t+h-60).clip(0)
            anchor=(q[...,2]-q[...,1])/8
            other=(q[s,:,2]-q[s,:,1])/8-anchor
            old,paid=old-anchor,paid-anchor
            def agree(x,y):
                return np.sign(x)*np.minimum(abs(x),abs(y))*(x*y>0)
            values=np.stack((old,paid,agree(old,other),other,agree(paid,other)),axis=2)
            mean=(values*valid[...,None]).sum(1,keepdims=True)/valid.sum(1)[:,None,None].clip(1)
            v+=(values-mean)*valid[...,None]
        centered=q-q.mean(1,keepdims=True)
        for j,ids in enumerate(([1],[0,1,2])):
            control=centered[:,:,ids]
            ct=control.transpose(0,2,1)
            out[a:b,:,5*j:5*j+5]=v-control@np.linalg.solve(ct@control+.001*np.eye(len(ids)),ct@v)
    return out


def moments(day):
    streams=stage_streams(day,'rolling')
    x=design(streams).reshape(-1,D)
    p=streams[-1].reshape(-1,3)
    y=onset.settled.load(day,'y').reshape(-1,3)
    code=tower.curve.codec()
    near=y[:,1].astype(float)*code[6]/code[5]
    far=y[:,2]-near
    rows=[]
    for k,label in ((1,y[:,1]),(2,y[:,2]),(1,far),(2,near)):
        mat=np.column_stack((np.ones(len(p)),p[:,k],label,x))
        rows.append(mat.T@mat)
    return np.stack(rows)


@lru_cache(maxsize=2)
def initial(day):
    return moments(day)


def weights(history,k):
    h=[initial(4),initial(5),*history]
    idx=TARGETS.index(k)
    first=np.arange(5)
    last=first+5
    w=stages.regularize(h,idx,np.zeros((2,D)),[first,last])
    def cov(i):
        return np.stack([r[i,1:,1:]/r[i,0,0]-np.outer(r[i,0,1:],r[i,0,1:])/r[i,0,0]**2 for r in h])
    g,other=cov(idx),cov(idx+2)
    gradients=g[:,2:,1]/(g[:,0,1]/g[:,0,0])[:,None]-g[:,2:,0]
    nuisance=other[:,2:,1]-other[:,2:,0]*(other[:,0,1]/other[:,0,0])[:,None]
    risk=g[:,2:,2:].mean(0)[np.ix_(last,last)]
    reg=risk+2*np.diag(risk.diagonal().clip(1e-6))
    mu=gradients[:,last].mean(0)
    mu*=mu**2/(mu**2+3*gradients[:,last].var(0)/len(h)+1e-12)
    cost=nuisance[:,last].mean(0)
    direction=np.linalg.solve(reg,mu)
    hedge=np.linalg.solve(reg,cost)
    direction-=hedge*(cost@direction)/(cost@hedge+1e-10)
    extra=np.zeros(D)
    extra[last]=.35*direction.clip(-1,1)
    return np.vstack((w,extra))


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    initial.cache_clear()
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    x=design(streams)
    for j,k in enumerate(TARGETS):
        if np.any(w[:,j]):
            p[...,k]+=(x@w[:,j]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
