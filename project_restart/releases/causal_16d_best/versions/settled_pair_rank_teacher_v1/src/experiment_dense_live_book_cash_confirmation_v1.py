"""Estimate the skill of issued book signals from already observed cash on independent stock panels."""
import sys
import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_book_portfolio_angle_v1 as angle

parent = angle.parent
ref,tower,rel,onset,strip = angle.ref,angle.tower,angle.rel,angle.onset,angle.strip
read_p,REFERENCE = angle.read_p,angle.REFERENCE
TARGETS = (2,)
ARMS = ('early_cash_confirmation','mature_cash_confirmation','agreement_across_maturities')
OUT = REFERENCE.parent/'dense_live_book_cash_confirmation_v1'
PANELS = np.random.default_rng(83411).permutation(50).reshape(2,25)


def train(end):
    return angle.train(end)[1]


def evidence(x,y,valid,h):
    common = (valid*y).sum(1)/valid.sum(1).clip(1)
    signal = (valid*x).sum(1)/valid.sum(1).clip(1)
    sy = common-parent.moving(common,180)
    sx = signal-parent.moving(signal,180)
    agreement = sx*sy
    energy = sx**2
    noise = sy**2
    dx = (x-signal[:,None])*valid
    dy = (y-common[:,None])*valid
    stats = np.stack((agreement,energy,noise,(dx*dy).mean(1),(dx**2).mean(1),(dy**2).mean(1)),1)
    avg = parent.moving(stats,160)
    a,b,c,d,e,f = avg.T
    clocks = np.maximum(0,np.arange(len(avg))-h+1)
    conf = clocks/(clocks+h*2)
    return np.stack((conf*np.tanh(3*a/(np.sqrt(b*c)+.0002)),
                     conf*np.tanh(6*d/(np.sqrt(e*f)+.0002))),axis=1)


def gates(z,q,move,ok):
    n = len(q)
    price = move.cumsum(0)
    gap = np.vstack((np.zeros(50),(~ok).cumsum(0)))
    curve = tower.physical(q,tower.curve.codec())
    result = []
    t = np.arange(n)
    for k,h in enumerate((5,20,60)):
        old = np.maximum(0,t-h)
        valid = (gap[t+1]==gap[old]) & (t[:,None]>=h)
        err = price-price[old]-curve[old,:,k]
        result.append(np.stack([evidence(z[old][:,panel],err[:,panel],valid[:,panel],h) for panel in PANELS]))
    early = .5*(result[0]+result[1])
    mature = result[2]
    agree = np.where(early*mature>0,np.sign(early)*np.minimum(abs(early),abs(mature)),0.)
    return early,mature,agree


def signals(raw,grid,p,bank):
    out = np.empty((*p.shape[:2],len(ARMS),1))
    for (a,b,x),(start,stop,move,ok) in zip(parent.features(raw,grid,p),tower.src.event.sessions(raw,grid)):
        assert (a,b)==(start,stop)
        q = p[a:b].astype(float)
        relative,market = angle.rotations(q[...,2],x[:,:103]@bank)
        z = relative+market
        for j,g in enumerate(gates(z,q,move,ok)):
            value = np.empty_like(z)
            for i,panel in enumerate(PANELS):
                other = g[1-i]
                value[:,panel] = market*other[:,0,None]+relative[:,panel]*other[:,1,None]
            out[a:b,:,j,0] = value
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
