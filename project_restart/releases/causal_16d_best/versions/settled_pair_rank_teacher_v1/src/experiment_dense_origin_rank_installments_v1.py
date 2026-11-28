"""Price intermediate forecast revisions and their subsequent cash settlement at the original rank state."""
import sys
import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_terminal_rank_installments_reference_v1 as ref

parent=ref.model
soft,tower,onset,rel,stages=parent.soft,parent.tower,parent.onset,parent.rel,parent.stages
TARGETS=(0,1,2)
ARMS=('first_mark','remaining_cash','all_available_marks')
D=6
STAGES=(*parent.STAGES,'origin_rank_installments')
OUT=ref.OUT.parent/'dense_origin_rank_installments_v1'
# (age, horizon channel, unexpired fraction). The last point is paid entirely in observable cash.
MARKS=(((0,0,1.),(2,0,.6),(5,0,0.)),
       ((0,1,1.),(15,0,1.),(20,0,0.)),
       ((0,2,1.),(40,1,1.),(55,0,1.),(60,0,0.)))


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[p]


def design(streams):
    raw,grid,p=streams
    code=tower.curve.codec()
    out=np.zeros((*p.shape[:2],D,3))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        groups=soft.memberships(q)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        stats=np.zeros((3,3,2,16,2))
        for t in range(0,len(m),5):
            stats*=np.exp(-5/600.)
            for k,marks in enumerate(MARKS):
                for j,((start,left,lf),(end,right,rf)) in enumerate(zip(marks,marks[1:])):
                    s=t-end
                    if s<0:
                        continue
                    valid=gap[t+1]==gap[s]
                    if valid.sum()<25:
                        continue
                    change=cash[t]-cash[s+start]+rf*q[t,:,right]-lf*q[s+start,:,left]
                    err=(change[valid]-change[valid].mean()).clip(-3,3)
                    g=groups[s,valid]
                    stats[k,j,...,0]+=np.einsum('sji,s->ji',g,err)
                    stats[k,j,...,1]+=g.sum(0)
                rates=stats[k,...,0]/(stats[k,...,1]+120)
                first=rates[0]
                tail=rates[1:].sum(0)
                z=np.einsum('tsji,mji->tsmj',groups[t:t+5],np.stack((first,tail,first+tail)))
                value=(z-z.mean(1,keepdims=True)).reshape(len(z),50,D)
                out[a+t:min(a+t+5,b),:,:,k]=value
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
        r=np.column_stack((np.ones(len(p)*50),p[...,k].ravel(),y[...,k].ravel(),x[...,k].reshape(-1,D)))
        rows.append(r.T@r)
    return np.stack(rows)


def weights(history,k):
    return stages.regularize(history,k,np.zeros((3,D)),np.arange(D).reshape(3,2))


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
