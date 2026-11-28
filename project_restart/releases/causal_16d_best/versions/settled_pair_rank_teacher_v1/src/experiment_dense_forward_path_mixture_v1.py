"""Predict probabilities of future return segments and integrate their payoffs at issuance."""
from functools import lru_cache
import sys

import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_open_spread_slots_v1 as base
from experiment_dense_paired_pressure_clock_v1 import pressure

tower,rel,strip,onset,ref = base.tower,base.rel,base.strip,base.onset,base.ref
read_p,REFERENCE = base.read_p,ref.OUT
OUT = REFERENCE.parent/'dense_forward_path_mixture_v1'
TARGETS = (2,)
ARMS = ('first_two_segments','conditional_second_segment','final_segment_continuation')
BASE = 3*3*2
EXTRA = 3*3*2
STATES = 8


def keys(raw,move,ok,p):
    q = tower.physical(p.astype(float),tower.curve.codec())
    path = move.cumsum(0)
    t = np.arange(len(move))
    near,far = q[...,1],q[...,2]-q[...,1]
    book,change = pressure(raw,ok)
    drift = path-path[(t-15).clip(0)]
    market = drift.mean(1,keepdims=True)
    recent = path-path[(t-4).clip(0)]
    chg = change.mean(2)
    bid = book.mean(2)
    for side in (1.,-1.):
        prior = (np.searchsorted((-.14,.14),side*near)*3
                 +np.searchsorted((-.18,.18),side*far))*2+(side*market>0)
        detail = (np.searchsorted((-.09,.09),side*chg)*3
                  +np.searchsorted((-.09,.09),side*(recent-.27*drift)))*2+(side*bid>0)
        yield side,prior*EXTRA+detail


@lru_cache(maxsize=12)
def history(day):
    raw,grid,y = [onset.settled.load(day,k) for k in ('x','time','y')]
    p = read_p(day)
    pred = p[...,2].astype(float)-p[...,2].mean(dtype=float)
    target = y[...,2].astype(float)-y[...,2].mean(dtype=float)
    slope = (pred*target).sum()/(pred**2).sum()
    error = target/max(.05,slope)-pred
    summary = np.zeros((BASE*EXTRA,STATES,2))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        t = np.arange(20+day%4,b-a-60,4)
        path = m.cumsum(0)
        gap = np.vstack((np.zeros(50),(~ok).cumsum(0)))
        valid = gap[t+61]==gap[t]
        legs = [path[t+h]-path[t+h-20] for h in (20,40,60)]
        for side,idx in keys(raw[a:b],m,ok,p[a:b]):
            # Each sign pair is evaluated under both directional conventions to avoid a hard decision at inference.
            state = sum(((side*leg)>.001).astype(int)*bit for bit,leg in zip((4,2,1),legs))
            pos = (idx[t]*STATES+state)[valid]
            for j,value in enumerate((None,(side*error[a+t])[valid])):
                summary[...,j] += np.bincount(pos,weights=value,minlength=BASE*EXTRA*STATES).reshape(-1,STATES)
    return summary.reshape(BASE,EXTRA,STATES,2)


def combine(counts,payoffs):
    n = counts[...,0]
    pooled = n.sum(1,keepdims=True)
    prior = (pooled+.5)/(pooled.sum(2,keepdims=True)+.5*STATES)
    prob = (n+250*prior)/(n.sum(2,keepdims=True)+250)
    # Estimate a state's payoff using other dates and only the incumbent-level bucket.
    stat = payoffs.sum(1,keepdims=True)
    overall = stat.sum(0,keepdims=True)
    value = (stat[...,1]+120*overall[...,1]/overall[...,0].clip(1))/(stat[...,0]+120)
    def implied(bits):
        # Bits specify future segments represented, with omitted segments averaged using prior odds.
        val = np.zeros((BASE,EXTRA))
        for k in np.unique(np.arange(STATES)&bits):
            ids = (np.arange(STATES)&bits)==k
            mass = prior[...,ids].sum(2)
            v = (prior[...,ids]*value[...,ids]).sum(2)/mass.clip(1e-8)
            val += (prob[...,ids].sum(2)-mass)*v
        return val
    ab,a,full = implied(6),implied(4),implied(7)
    return np.stack((ab,ab-a,full-ab),axis=2)


def train(end):
    rows = np.stack([history(d) for d in range(4,end)])
    a,b = rows[::2].sum(0),rows[1::2].sum(0)
    return (.5*(combine(a,b)+combine(b,a))).ravel()


def signals(raw,grid,p,bank):
    tab = bank.reshape(BASE*EXTRA,len(ARMS))
    out = np.zeros((*p.shape[:2],len(ARMS),1))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        for side,idx in keys(raw[a:b],m,ok,p[a:b]):
            out[a:b,:,: ,0] += .5*side*tab[idx]*ok[...,None]
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
