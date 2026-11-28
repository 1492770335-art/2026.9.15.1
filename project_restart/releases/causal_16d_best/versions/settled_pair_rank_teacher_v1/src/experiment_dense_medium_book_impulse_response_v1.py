"""Estimate delayed returns after a medium-forecast revision from already completed five-tick intervals."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_medium_cash_innovation_v1 as prior
import prepare_dense_medium_cash_innovation_reference_v1 as ref

tower,rel,onset,stages = prior.tower,prior.rel,prior.onset,prior.stages
TARGETS = (2,)
ARMS = ('delayed_return','unexpected_delayed_return','two_cohorts_agree')
D = 3
STAGES = (*prior.STAGES,'observed_medium_revision_impulse_response')
OUT = ref.OUT.parent/'dense_medium_book_impulse_response_v1'
weights = prior.weights
AGES = 5*np.arange(14)


def stage_streams(day,kind):
    grid,old,medium = prior.stage_streams(day,kind)
    current = stages.streams_with_grid(day,kind,(),ref.OUT)[-1]
    return [onset.settled.load(day,'x')[:len(current)],grid,old,medium,current]


def slopes(gram,cross):
    # Penalize rough responses across adjacent five-tick lag coefficients.
    diff = np.diff(np.eye(len(gram)),axis=0)
    scale = gram.diagonal().mean().clip(1e-9)
    return np.linalg.solve(gram+scale*(2*np.eye(len(gram))+3*diff.T@diff),cross).clip(-4,4)


def response(dx,quoted,move,ok):
    n = len(dx)
    out = np.zeros((n,50,D))
    dx = dx-dx.mean(1,keepdims=True)
    t = np.arange(n)
    shock = dx-dx[(t-5).clip(0)]
    price = move.cumsum(0)
    gaps = np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
    gram = np.zeros((2,len(AGES),len(AGES)))
    cross = np.zeros((2,len(AGES),2))
    for first in range(100,n,20):
        # Four disjoint five-tick cash observations are available by the update time.
        due = np.arange(first-15,first+1,5)
        origins = due-5
        ids = origins[:,None]-AGES
        state = shock[ids].transpose(0,2,1)
        valid = gaps[due+1]==gaps[origins]
        raw_cash = price[due]-price[origins]
        y = np.stack((raw_cash,raw_cash-quoted[origins,:,0]),2)
        y -= (y*valid[...,None]).sum(1,keepdims=True)/valid.sum(1)[:,None,None].clip(1)
        state -= (state*valid[...,None]).sum(1,keepdims=True)/valid.sum(1)[:,None,None].clip(1)
        side = first//20%2
        xx,yy = state[valid],y[valid]
        gram[side] = .87*gram[side]+xx.T@xx
        cross[side] = .87*cross[side]+xx.T@yy
        total = slopes(gram.sum(0),cross.sum(0))
        halves = [slopes(g,c) for g,c in zip(gram,cross)]
        shared = np.where(halves[0]*halves[1]>0,np.sign(halves[0])*np.minimum(abs(halves[0]),abs(halves[1])),0.)
        horizon = np.arange(first,min(first+20,n))
        # Integrate only shocks that have already occurred over the future 20-to-60 tick interval.
        x = np.zeros((len(horizon),50,len(AGES)))
        for offset in range(20,60,5):
            j = offset//5
            x[:,:,j:] += shock[horizon[:,None]+offset-AGES[j:]].transpose(0,2,1)
        out[horizon,:,:2] = x@total
        out[horizon,:,2] = x@shared[:,1]
    return out


def design(streams):
    raw,grid,old,medium,p = streams
    result = np.zeros((*p.shape[:2],D))
    code = tower.curve.codec()
    for a,b,move,ok in tower.src.event.sessions(raw,grid):
        previous = tower.physical(old[a:b].astype(float),code)
        q = tower.physical(p[a:b].astype(float),code)
        dx = tower.physical(medium[a:b].astype(float),code)[...,1]-previous[...,1]
        sig = response(dx,q,move,ok)
        result[a:b] = np.exp(q[...,2,None]*code[0]/code[6])*np.expm1(sig*code[0]/code[6])*code[6]/code[0]
    return result


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    p[...,2:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
