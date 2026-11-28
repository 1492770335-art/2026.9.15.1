"""Transfer observed later installments between stocks with similar current forecast curves."""
import sys
import numpy as np
import torch
import experiment_dense_short_error_variance_ratio_v1 as base

ref, tower, onset, rel, stages = base.ref, base.tower, base.onset, base.rel, base.stages
stage_streams = base.stage_streams
TARGETS = (2,)
ARMS = ('realized_later_legs','repriced_later_legs','settlement_innovation')
D = 6
STAGES = (*ref.model.STAGES, 'rank_cell_deferred_curve')
OUT = ref.OUT.parent / 'dense_rank_cell_deferred_curve_v1'


def cells(q):
    parts = np.stack((q[...,0],q[...,1]-q[...,0],q[...,2]-q[...,1]),axis=2)
    ranks = np.argsort(np.argsort(parts,axis=1,kind='stable'),axis=1,kind='stable')
    # Pool across stocks while keeping the signs and steepness of the forecast curve.
    bins = (ranks*4)//50
    return np.stack((4*bins[...,0]+bins[...,2],4*bins[...,1]+bins[...,2]),axis=2)


def design(streams):
    raw,grid,p=streams
    out=np.zeros((*p.shape[:2],D))
    code=tower.curve.codec()
    for a,b,move,ok in tower.src.event.sessions(raw,grid):
        price=move.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        q=tower.physical(p[a:b].astype(float),code)
        group=cells(q)
        # At t+20 and t+40 we have actual new forecasts for each deferred installment.
        # At t+40 and t+60 we can also measure both realized payouts.
        stats=np.zeros((2,2,2,16,2))
        for t in range(0,len(q),5):
            stats*=np.exp(-5/600.)
            for leg,delay in enumerate((20,40)):
                for settled,offset in enumerate((delay,delay+20)):
                    s=t-offset
                    if s<0:
                        continue
                    good=gap[t+1]==gap[s]
                    if good.sum()<25:
                        continue
                    value=price[t]-price[t-20] if settled else q[t,:,1]
                    error=value-(q[s,:,2]-q[s,:,1])*.5
                    error=(error-error[good].mean()).clip(-3.,3.)
                    for j in range(2):
                        g=group[s,good,j]
                        stats[leg,settled,j,:,0]+=np.bincount(g,weights=error[good],minlength=16)
                        stats[leg,settled,j,:,1]+=np.bincount(g,minlength=16)
            means=stats[...,0]/(160+stats[...,1])
            quotes,cash=means.sum(0)
            bank=np.stack((cash,quotes,cash-quotes))
            sl=slice(t,t+5)
            for mode in range(3):
                for j in range(2):
                    v=bank[mode,j][group[sl,:,j]]
                    out[a+t:min(a+t+5,b),:,2*mode+j]=v-v.mean(1,keepdims=True)
    return out


def weights(history,k):
    ids=np.arange(D).reshape(3,2)
    return stages.regularize(history,0,np.zeros((3,D)),ids)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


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
