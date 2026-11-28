"""Forecast later settlement errors by integrating over possible future forecast-rank cells."""
import sys
import numpy as np
import torch
import prepare_dense_paired_rank_cell_settlements_reference_v1 as ref

base=ref.model
tower,onset,rel,stages=base.tower,base.onset,base.rel,base.stages
TARGETS=(2,)
ARMS=('future_cell_average','future_cell_above_direct','origin_specific_innovation')
D=6
STAGES=(*base.STAGES,'rank_transition_settlement')
OUT=ref.OUT.parent/'dense_rank_transition_settlement_v1'


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[p]


def design(streams):
    raw,grid,p=streams
    out=np.zeros((*p.shape[:2],D))
    code=tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        cells=base.base.cells(q)
        # Transition counts become available before a subsequent mark has matured.
        transition=np.zeros((2,2,16,16))
        settled=np.zeros((2,16,2))
        original=np.zeros((2,2,16,3))
        for t in range(0,len(q),5):
            decay=np.exp(-5/600.)
            transition*=decay
            settled*=decay
            original*=decay
            u=t-15
            prior=settled[...,0]/(settled[...,1]+120)
            if u>=0:
                valid=gap[t+1]==gap[u]
                if valid.sum()>=25:
                    error=cash[t]-cash[u]+q[t,:,0]-q[u,:,1]
                    error=(error-error[valid].mean()).clip(-3,3)
                    for j in range(2):
                        group=cells[u,valid,j]
                        settled[j,:,0]+=np.bincount(group,error[valid],minlength=16)
                        settled[j,:,1]+=np.bincount(group,minlength=16)
            for leg,h in enumerate((20,40)):
                s=t-h
                if s>=0:
                    valid=gap[t+1]==gap[s]
                    for j in range(2):
                        pair=cells[s,valid,j]*16+cells[t,valid,j]
                        transition[leg,j]+=np.bincount(pair,minlength=256).reshape(16,16)
                s=u-h
                if s<0:
                    continue
                valid=gap[t+1]==gap[s]
                if valid.sum()<25:
                    continue
                surprise=cash[t]-cash[u]+q[t,:,0]-q[u,:,1]
                error=(surprise[valid]-surprise[valid].mean()).clip(-3,3)
                for j in range(2):
                    key=cells[s,valid,j]
                    predicted=prior[j,cells[u,valid,j]]
                    for k,value in enumerate((error,error-predicted,np.ones_like(error))):
                        original[leg,j,:,k]+=np.bincount(key,value,minlength=16)
            # The prior for an unseen origin is the marginal destination distribution.
            marginal=transition.sum(2,keepdims=True)+1
            counts=transition+32*marginal/marginal.sum(-1,keepdims=True)
            prob=counts/counts.sum(-1,keepdims=True)
            current=settled[...,0]/(settled[...,1]+120)
            avg=np.einsum('ljxy,jy->jx',prob,current)
            direct,unexplained=np.moveaxis((original[...,:2]/(original[...,2:]+160)).sum(0),-1,0)
            banks=(avg,avg-direct,unexplained)
            for mode,v in enumerate(banks):
                term=v[np.arange(2),cells[t:t+5]]
                out[a+t:min(a+t+5,b),:,2*mode:2*mode+2]=term-term.mean(1,keepdims=True)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def weights(history,k):
    return stages.regularize(history,0,np.zeros((3,D)),np.arange(D).reshape(3,2))


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
