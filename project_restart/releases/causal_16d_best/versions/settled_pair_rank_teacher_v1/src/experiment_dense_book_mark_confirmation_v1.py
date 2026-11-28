"""Track the repricing of a previous 60-tick forecast at a constant expiry after five or twenty ticks."""
import sys
import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_live_book_cash_confirmation_v1 as live

angle,parent = live.angle,live.parent
ref,tower,rel,onset,strip = live.ref,live.tower,live.rel,live.onset,live.strip
read_p,REFERENCE,TARGETS = live.read_p,live.REFERENCE,live.TARGETS
OUT = REFERENCE.parent/'dense_book_mark_confirmation_v1'
ARMS = ('marked_at_five','marked_at_twenty','cash_and_quote_confirm')


def train(end):
    rows = [parent.record(d) for d in range(4,end)]
    grams = np.stack([g[:103,:103] for g,_ in rows])
    pay = np.stack([p[:103,:,1] for _,p in rows])
    return angle.prior.coefficients(grams,pay)


def gates(z,q,move,ok):
    curve = tower.physical(q,tower.curve.codec())
    price = move.cumsum(0)
    gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
    t = np.arange(len(z))
    marks = []
    for j,h in enumerate((5,20)):
        old = (t-h).clip(0)
        good = (gaps[t+1]==gaps[old])&(t[:,None]>=h)
        cash = price-price[old]
        # At age h the original 60-tick claim has 60-h ticks left to run.
        remaining = curve[...,2]+h/40.*(curve[...,1]-curve[...,2])
        mark = cash+remaining-curve[old,:,2]
        settled = cash-curve[old,:,j]
        def observed(error):
            return np.stack([live.evidence(z[old][:,panel],error[:,panel],good[:,panel],h)
                             for panel in live.PANELS])
        marks.append(observed(mark))
        if h==20:
            early = observed(settled)
    combined = np.where(early*marks[1]>0,np.sign(early)*np.minimum(abs(early),abs(marks[1])),0.)
    return (*marks,combined)


def panels(raw,grid,p,bank):
    for (a,b,x),(start,stop,move,ok) in zip(parent.features(raw,grid,p),tower.src.event.sessions(raw,grid)):
        assert (start,stop)==(a,b)
        q = p[a:b].astype(float)
        relative,market = angle.rotations(q[...,2],x[:,:103]@bank)
        yield a,b,q,move,ok,relative,market


def signals(raw,grid,p,bank):
    out = np.zeros((*p.shape[:2],len(ARMS),1))
    for a,b,q,move,ok,relative,market in panels(raw,grid,p,bank):
        for j,g in enumerate(gates(relative+market,q,move,ok)):
            for i,panel in enumerate(live.PANELS):
                trusted = g[1-i]
                out[a:b,panel,j,0] = market*trusted[:,0,None]+relative[:,panel]*trusted[:,1,None]
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
