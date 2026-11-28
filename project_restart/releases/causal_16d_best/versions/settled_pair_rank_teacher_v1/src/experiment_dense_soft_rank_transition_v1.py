"""Forecast settlement errors through smooth, causal state transitions between relative forecast quartiles."""
import sys
import numpy as np
import torch
from scipy.special import expit
import experiment_dense_rank_transition_settlement_v1 as hard

ref,tower,rel,onset,stages=hard.ref,hard.tower,hard.rel,hard.onset,hard.stages
TARGETS,ARMS,D=hard.TARGETS,hard.ARMS,hard.D
stage_streams=hard.stage_streams
OUT=ref.OUT.parent/'dense_soft_rank_transition_v1'
STAGES=(*ref.model.STAGES,'soft_rank_transition')


def memberships(q):
    parts=np.diff(q,axis=2,prepend=0.)
    cut=np.quantile(parts,[.25,.5,.75],axis=1).transpose(1,2,0)
    width=.10*(parts.std(1)+.015)
    gate=expit((parts[...,None]-cut[:,None,:,:])/width[:,None,:,None])
    bins=np.concatenate((1-gate[...,:1],gate[...,:-1]-gate[...,1:],gate[...,-1:]),axis=3)
    return (bins[:,:,:2,:,None]*bins[:,:,2:3,None,:]).reshape(len(q),50,2,16)


def design(streams):
    raw,grid,p=streams
    out=np.zeros((*p.shape[:2],D))
    code=tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        cells=memberships(q)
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
                    error=(error[valid]-error[valid].mean()).clip(-3,3)
                    settled[...,0]+=np.einsum('sji,s->ji',cells[u,valid],error)
                    settled[...,1]+=cells[u,valid].sum(0)
            for leg,h in enumerate((20,40)):
                s=t-h
                if s>=0:
                    valid=gap[t+1]==gap[s]
                    left=cells[s,valid].transpose(1,2,0)
                    right=cells[t,valid].transpose(1,0,2)
                    transition[leg]+=left@right
                s=u-h
                if s<0:
                    continue
                valid=gap[t+1]==gap[s]
                if valid.sum()<25:
                    continue
                surprise=cash[t]-cash[u]+q[t,:,0]-q[u,:,1]
                error=(surprise[valid]-surprise[valid].mean()).clip(-3,3)
                predicted=np.einsum('sji,ji->sj',cells[u,valid],prior)
                original[leg,...,0]+=np.einsum('sji,s->ji',cells[s,valid],error)
                original[leg,...,1]+=np.einsum('sji,sj->ji',cells[s,valid],error[:,None]-predicted)
                original[leg,...,2]+=cells[s,valid].sum(0)
            marginal=transition.sum(2,keepdims=True)+1
            counts=transition+32*marginal/marginal.sum(-1,keepdims=True)
            prob=counts/counts.sum(-1,keepdims=True)
            current=settled[...,0]/(settled[...,1]+120)
            avg=np.einsum('ljxy,jy->jx',prob,current)
            direct,unexplained=np.moveaxis((original[...,:2]/(original[...,2:]+160)).sum(0),-1,0)
            term=np.einsum('tsjx,mjx->tsmj',cells[t:t+5],np.stack((avg,avg-direct,unexplained)))
            out[a+t:min(a+t+5,b)]=(term-term.mean(1,keepdims=True)).reshape(len(term),50,D)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


weights=hard.weights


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
