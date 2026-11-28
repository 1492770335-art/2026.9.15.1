"""Couple bid and ask outcome mixtures through a causal model of the future quoted spread."""
from functools import lru_cache
import sys

import numpy as np
import torch
from scipy.special import softmax

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_quote_law_likelihood_v1 as likelihood

online = likelihood.online
stages,tower,rel,onset,side,ref = online.stages,online.tower,online.rel,online.onset,online.side,online.ref
read_p,strip,REFERENCE = likelihood.read_p,tower.strip,ref.OUT
OUT = stages.ROOT/'dense_joint_spread_tilt_v1'
TARGETS = (1,2)
ARMS = ('spread_floor','conditional_spread','joint_probability_tilt')
BINS = 8*4*3


def quote_state(sp):
    t = np.arange(len(sp))[:,None]
    prev = np.vstack((sp[:1],sp[:-1]))
    age = t-np.maximum.accumulate(np.where(sp!=prev,t,0),axis=0)
    trend = sp-stages.moving(sp.astype(float),18)
    return ((sp.clip(1,8)-1)*4+np.searchsorted((2,8,24),age))*3+np.searchsorted((-.3,.3),trend)


@lru_cache(maxsize=16)
def spread_history(day):
    raw,grid = [onset.settled.load(day,k) for k in ('x','time')]
    geo = online.source.network(4).spacing.cpu().numpy()
    sp = 1+np.rint((raw[...,39].astype(float)-geo[0])/geo[1]).astype(int)
    sums = np.zeros((2,BINS,3))
    for a,b,_,ok in tower.src.event.sessions(raw,grid):
        s = sp[a:b]
        state = quote_state(s)
        gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
        for j,h in enumerate((20,60)):
            t = np.arange(day%3,b-a-h,3)
            use = (gaps[t+h+1]==gaps[t])&(s[t]>=1)&(s[t+h]>=1)
            delta = (s[t+h]-s[t])[use].clip(-12,12)
            idx = state[t][use]
            for k,x in enumerate((np.ones(len(idx)),delta,delta**2)):
                sums[j,:,k] += np.bincount(idx,weights=x,minlength=BINS)
    return sums


def train(end):
    table = sum(spread_history(day) for day in range(end)).reshape(2,8,12,3)
    broad = table.sum(2,keepdims=True)
    table += 180*broad/broad[...,:1].clip(1)
    means = table[...,1:]/table[...,:1].clip(1)
    means[...,1] = (means[...,1]-means[...,0]**2).clip(.08)
    return np.r_[4 if end==6 else end,means.ravel()]


def corrections(raw,grid,bank):
    prob,means,vol,spread,tick = online.law(raw,int(bank[0]))
    table = bank[1:].reshape(2,BINS,2)
    out = np.empty((len(raw),50,len(ARMS),2))
    for a,b,_,ok in tower.src.event.sessions(raw,grid):
        s = spread[a:b]
        state = quote_state(s)
        for j in range(2):
            p = prob[a:b,:,:,j+1].astype(float)
            mu = means[a:b,:,:,j+1].astype(float)
            scale = tick[a:b]*side.phase.inn.SCALE[j+1]/vol[a:b]
            expected = (p*mu).sum(-1)
            signed_width = expected.mean(-1)
            # (bid+ask)/2 in the side network's coordinates equals minus the normalized spread change.
            wanted = -table[j,state,0]*scale
            floor = (s-1)*scale
            wanted = np.minimum(wanted,floor)
            var = (p*(mu-expected[...,None])**2).sum(-1)
            cov = (var[:,:,0]-var[:,:,1])*.25
            risk = var.sum(-1)*.25
            noise = .08+table[j,state,1]*scale**2
            slope = cov/(risk+noise)
            out[a:b,:,0,j] = slope*np.minimum(floor-signed_width,0.)
            out[a:b,:,1,j] = slope*(wanted-signed_width)
            # Exponential tilting of both side distributions changes their expected width together.
            rate = ((wanted-signed_width)/(2*(risk+noise))).clip(-.85,.85)
            adjusted = softmax(np.log(p.clip(1e-8))+rate[:,:,None,None]*mu,axis=-1)
            shifted = ((adjusted-p)*mu).sum(-1)
            out[a:b,:,2,j] = (shifted[:,:,0]-shifted[:,:,1])*.5
            out[a:b,:,:,j] *= (vol[a:b]*ok*(s>=1))[:,:,None]
    return out


def signals(raw,grid,p,bank):
    return corrections(raw,grid,bank)


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
