"""Update a finite-horizon book value curve with settled five-tick transitions inside a session."""
import sys
import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_book_mark_confirmation_v1 as mark

parent,angle = mark.parent,mark.angle
ref,tower,rel,onset,strip = mark.ref,mark.tower,mark.rel,mark.onset,mark.strip
read_p,REFERENCE = mark.read_p,mark.REFERENCE
OUT = REFERENCE.parent/'dense_online_book_value_curve_v1'
TARGETS = (1,2)
ARMS = ('revised_future_quotes','finite_horizon_bootstrap','long_settlement_control')
D = 10
H = np.arange(5,61,5)
INTERPOLATE = np.stack([np.interp(H,(0,5,20,60),np.eye(4)[j]) for j in (1,2,3)])


def train(end):
    cov = np.mean([parent.record(d)[0][:103,:103] for d in range(4,end)],axis=0)
    proj = np.eye(103)[:,3:]
    proj[:3] = -parent.base.solve(cov[:3,:3],cov[:3,3:],.1)
    g = proj.T@cov@proj
    sd = g.diagonal().clip(1e-9)**.5
    eig,v = np.linalg.eigh(g/np.outer(sd,sd))
    return proj@(v[:,-D:]/(sd[:,None]*np.sqrt(eig[-D:].clip(0)+1)))


def updates(x,curve,move,ok):
    # Returns and value estimates are in the same additive log-price units.
    knots = curve@INTERPOLATE
    price = move.cumsum(0)
    gaps = np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
    out = np.zeros((len(x),50,3,2))
    inv = np.eye(D)/60.
    weights = np.zeros((D,50,12,2))
    direct = np.zeros((2,D,50))
    direct_inv = np.stack((inv.copy(),inv.copy()))
    for t in range(5,len(x),5):
        origin = t-5
        old = x[origin]
        observed = price[t]-price[origin]
        # A 60-tick claim issued five ticks ago now has 55 ticks left.
        residual = observed[:,None]+np.pad(knots[t,:,:-1],((0,0),(1,0)))-knots[origin]
        valid = (gaps[t+1]==gaps[origin])[:,None]
        future = np.einsum('d,dsj->sj',x[t],weights[...,1])
        bootstrap = residual+np.pad(future[:,:-1],((0,0),(1,0)))
        target = np.stack((residual,bootstrap),axis=-1)
        pred = np.einsum('d,dsjk->sjk',old,weights)
        step = inv@old
        step /= 1+old@step
        weights += step[:,None,None,None]*((target-pred).clip(-3,3)*valid[...,None])
        inv -= np.outer(step,old@inv)
        inv = .5*(inv+inv.T)/.989
        stop = min(len(x),t+5)
        for i,h in enumerate((20,60)):
            index = h//5-1
            z = (x[t:stop]@weights[:,:,index,:].reshape(D,-1)).reshape(-1,50,2)
            out[t:stop,:,:2,i] = z
            if t>=h:
                early = x[t-h]
                gain = direct_inv[i]@early
                gain /= 1+early@gain
                err = price[t]-price[t-h]-knots[t-h,:,index]-early@direct[i]
                complete = gaps[t+1]==gaps[t-h]
                direct[i] += np.outer(gain,err.clip(-3,3)*complete)
                direct_inv[i] -= np.outer(gain,early@direct_inv[i])
                direct_inv[i] = .5*(direct_inv[i]+direct_inv[i].T)/.989
                out[t:stop,:,2,i] = x[t:stop]@direct[i]
    return out


def signals(raw,grid,p,bank):
    out = np.zeros((*p.shape[:2],len(ARMS),len(TARGETS)))
    code = tower.curve.codec()
    for (a,b,data),(start,stop,m,ok) in zip(parent.features(raw,grid,p),tower.src.event.sessions(raw,grid)):
        assert (start,stop)==(a,b)
        q = p[a:b].astype(float)
        curve = tower.physical(q,code)
        fitted = updates((data[:,:103]@bank).clip(-4,4),curve,m,ok)
        for k,target in enumerate(TARGETS):
            unit = code[4+target]*np.exp(curve[...,target]*code[0]/code[6])/code[6]
            for j in range(len(ARMS)):
                r,avg = angle.rotations(q[...,target],fitted[:,:,j,k]*unit)
                out[a:b,:,j,k] = r+avg
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
