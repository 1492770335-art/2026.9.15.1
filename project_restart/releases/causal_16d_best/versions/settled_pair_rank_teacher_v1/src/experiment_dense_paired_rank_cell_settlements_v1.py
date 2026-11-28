"""Estimate forecast errors conditioned on the original stock rank at matched later expiries."""
import sys
import numpy as np
import torch
import prepare_dense_rank_cell_deferred_curve_reference_v1 as ref

base=ref.model
tower,onset,rel,stages=base.tower,base.onset,base.rel,base.stages
TARGETS=(2,)
ARMS=('paired_cash_error','both_later_legs_agree','earlier_mark_to_expiry')
D=6
OUT=ref.OUT.parent/'dense_paired_rank_cell_settlements_v1'
STAGES=(*base.STAGES,'paired_rank_cell_settlements')


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[p]


def design(streams):
    raw,grid,p=streams
    out=np.zeros((*p.shape[:2],D))
    code=tower.curve.codec()
    for a,b,move,ok in tower.src.event.sessions(raw,grid):
        cash=move.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        q=tower.physical(p[a:b].astype(float),code)
        group=base.cells(q)
        stats=np.zeros((2,2,2,16,2))
        for t in range(0,len(q),5):
            stats*=np.exp(-5/600.)
            for leg,delay in enumerate((20,40)):
                for j,obs_age in enumerate((20,15)):
                    u=t-obs_age
                    s=u-delay
                    if s<0:
                        continue
                    valid=gap[t+1]==gap[s]
                    if valid.sum()<25:
                        continue
                    error=cash[t]-cash[u]-q[u,:,1]
                    if j==1:
                        error=error+q[t,:,0]
                    error=(error-error[valid].mean()).clip(-3,3)
                    for h in range(2):
                        g=group[s,valid,h]
                        stats[leg,j,h,:,0]+=np.bincount(g,weights=error[valid],minlength=16)
                        stats[leg,j,h,:,1]+=np.bincount(g,minlength=16)
            means=stats[...,0]/(160+stats[...,1])
            left,right=means[:,0]
            shared=np.where(left*right>0,np.sign(left)*np.minimum(abs(left),abs(right)),0.)
            banks=(left+right,2*shared,means[:,1].sum(0))
            sl=slice(t,t+5)
            for mode,bank in enumerate(banks):
                for j in range(2):
                    v=bank[j][group[sl,:,j]]
                    out[a+t:min(a+t+5,b),:,2*mode+j]=v-v.mean(1,keepdims=True)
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
