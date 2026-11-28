"""Track nested spread openings and estimate which side pays when each open level closes."""
from functools import lru_cache
import sys

import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_joint_spread_tilt_v1 as tilt
from experiment_dense_paired_pressure_clock_v1 import pressure

stages,tower,rel,onset,side,ref = tilt.stages,tilt.tower,tilt.rel,tilt.onset,tilt.side,tilt.ref
strip,REFERENCE,read_p = tilt.strip,tilt.REFERENCE,tilt.read_p
OUT = stages.ROOT/'dense_open_spread_slots_v1'
TARGETS = (1,2)
ARMS = ('first_closing_move','payoff_through_closure','unusual_closure_payoff')
LEVELS = (2,3,4,5,6)
BINS = 3*4*3*3


def tapes(raw,grid):
    geo = dict(tick=tilt.online.source.network(4).tick.cpu().numpy(),
               spacing=tilt.online.source.network(4).spacing.cpu().numpy())
    spread,quantum,_,_,usable = side.lattice.quotes(raw,geo)
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        s = spread[a:b]
        depth,_ = pressure(raw[a:b],ok)
        book = depth.mean(2)
        t = np.arange(len(m))[:,None]
        ids = np.arange(m.shape[1])[None,:]
        prev = np.vstack((s[:1],s[:-1]))
        prev_ok = np.vstack((np.zeros_like(ok[:1]),ok[:-1]))
        valid = ok&prev_ok&usable[a:b]
        width = quantum[a:b]*side.phase.inn.SCALE[2]
        path = m.cumsum(0)
        levels = []
        for level in LEVELS:
            opened = (prev<level)&(s>=level)&valid&(abs(m)>.001)
            reset = (s<level)|(~ok)|((prev<level)&(s>=level))
            last = np.maximum.accumulate(np.where(opened|reset,t,-1),axis=0)
            origin = last.clip(0)
            live = (last>=0)&opened[origin,ids]&(s>=level)&ok
            sign = np.sign(m[origin,ids])
            # Express the book, subsequent price drift and closing return in the opening side's coordinates.
            orient = sign*book
            drift = sign*(path-path[origin,ids])/(width+.001)
            age = np.searchsorted((3,12,40),t-origin)
            band = min(level-2,2)
            state = ((band*4+age)*3+np.searchsorted((-.08,.08),orient))*3+np.searchsorted((-.8,.8),drift)
            levels.append((state,live,sign))
        yield a,b,m,ok,s,prev,valid,width,path,levels


@lru_cache(maxsize=16)
def history(day):
    raw,grid = [onset.settled.load(day,k) for k in ('x','time')]
    sums = np.zeros((2,BINS,5))
    for a,b,m,ok,s,prev,valid,width,path,levels in tapes(raw,grid):
        t = np.arange(len(m))[:,None]
        ids = np.arange(50)[None,:]
        gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
        for level,(state,live,sign) in zip(LEVELS,levels):
            closes = (s<level)&(prev>=level)
            close = np.minimum.accumulate(np.where(closes,t,len(m))[::-1],axis=0)[::-1]
            hit = close.clip(max=len(m)-1)
            exit_cash = m[hit,ids]/np.maximum(prev[hit,ids]-s[hit,ids],1)
            for j,h in enumerate((20,60)):
                end = (t+h).clip(max=len(m)-1)
                mask = live&(t+h<len(m))&(gaps[end+1,ids]==gaps[t,ids])&(t%4==day%4)
                within = (close<=end)&valid[hit,ids]
                after = np.minimum(hit+5,end)
                post = (path[after,ids]-path[hit,ids])/np.maximum(prev[hit,ids]-s[hit,ids],1)
                z = sign*exit_cash/(width+.001)
                tail = sign*post/(width+.001)
                key = state[mask]
                for k,v in enumerate((np.ones_like(m),within,within*z.clip(-5,5),within*tail.clip(-6,6),within*z*z)):
                    sums[j,:,k] += np.bincount(key,weights=v[mask],minlength=BINS)
    return sums


def train(end):
    s = sum(history(d) for d in range(end)).reshape(2,3,4,9,5)
    pooled = s.sum(3,keepdims=True)
    base = pooled[...,2]/pooled[...,0].clip(1)
    combined = s+300*pooled/pooled[...,:1].clip(1)
    cash = combined[...,2]/combined[...,0].clip(1)
    after = combined[...,3]/combined[...,0].clip(1)
    return np.stack((cash,cash+after,cash-base),axis=-1).reshape(2,BINS,3).ravel()


def signals(raw,grid,p,bank):
    table = bank.reshape(2,BINS,3)
    out = np.zeros((*p.shape[:2],3,2))
    for a,b,m,ok,s,prev,valid,width,path,levels in tapes(raw,grid):
        for state,live,sign in levels:
            for j in range(2):
                # Training payoffs are in ticks. Convert to the same return scale as the target.
                scale = width*(side.phase.inn.SCALE[j+1]/side.phase.inn.SCALE[2])
                out[a:b,:,:,j] += (sign*live*scale)[...,None]*table[j,state]
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
