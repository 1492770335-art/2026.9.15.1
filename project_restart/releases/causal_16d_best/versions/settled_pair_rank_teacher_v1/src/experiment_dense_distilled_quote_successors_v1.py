"""Fit the distal residual using future medium forecasts as training-only auxiliary targets."""
import sys
import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_unexpired_quote_innovation_reference_v1 as ref

prior = ref.model
tower, rel, onset, stages = prior.tower, prior.rel, prior.onset, prior.stages
TARGETS = (2,)
ARMS = ('future_medium_forecasts', 'settled_distal_error', 'separate_successor_errors')
STAGES = (*prior.STAGES, 'distilled_quote_successors')
OUT = ref.OUT.parent/'dense_distilled_quote_successors_v1'
D = 30


def stage_streams(day, kind):
    p = ref.read_p(day) if kind == 'rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return [onset.settled.load(day, key)[:len(p)] for key in ('x','time')] + [p]


def center(x):
    return x-x.mean(1, keepdims=True)


def features(raw, q, move, ok):
    book = np.tanh(.6*np.arcsinh(raw[..., [41,50,54]])) - np.tanh(.6*np.arcsinh(raw[..., [42,51,55]]))
    steps = np.stack((q[...,0],q[...,1]-q[...,0],q[...,2]-q[...,1]),axis=2)
    basic = center(np.concatenate((steps,book,move[...,None]),axis=2))
    fast = stages.moving(basic,7)
    slow = stages.moving(basic,55)
    previous = slow[:,:,:3]
    strength = np.tanh(7*np.abs(previous))
    interaction = np.concatenate((basic[:,:,:3]*strength,basic[:,:,3:6]*np.tanh(7*previous),
                                  (fast[:,:,3:6]-slow[:,:,3:6])*strength),axis=2)
    x = center(np.concatenate((basic, fast-slow, slow, interaction),axis=2)*ok[...,None])
    own = center(q[...,2,None])
    return x-own*(x*own).sum(1,keepdims=True)/((own**2).sum(1,keepdims=True)+1e-8)


def chunks(streams):
    raw,grid,p = streams
    code = tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q = tower.physical(p[a:b].astype(float),code)
        x = features(raw[a:b],q,m,ok)
        yield a,b,x,q,m,ok


def moments(day):
    streams = stage_streams(day,'rolling')
    y = onset.settled.load(day,'y')
    g = np.zeros((2,D+3,D+3))
    for a,b,x,q,move,ok in chunks(streams):
        flat = x.reshape(-1,D)
        v = np.column_stack((np.ones(len(flat)),streams[-1][a:b,:,2].ravel(),y[a:b,:,2].ravel(),flat))
        g[0] += v.T@v
        t = np.arange(day%5,b-a-60,5)
        path = move.cumsum(0)
        gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
        valid = gaps[t+61]==gaps[t]
        deferred = q[t,:,2]-q[t,:,1]
        later = q[t+20,:,1]+q[t+40,:,1]
        observed = path[t+60]-path[t+20]
        values = np.stack((later-deferred, observed-deferred, observed-later),axis=2)
        values -= (values*valid[...,None]).sum(1,keepdims=True)/valid.sum(1)[:,None,None].clip(1)
        v = np.concatenate((values,x[t]),axis=2)[valid]
        g[1] += v.T@v
    return g


def weights(history,k):
    aux = np.stack([r[1] / r[0,0,0] for r in history])
    cov = aux.mean(0)[3:,3:]
    risk = np.diag(cov.diagonal().clip(.00001))
    rhs = aux[:,3:,:3]
    mean = rhs.mean(0)
    shrunk = mean**3/(mean**2+2*rhs.var(0)/len(aux)+1e-15)
    bank = np.linalg.solve(cov+1.4*risk,shrunk)
    directions = [bank[:,:1],bank[:,1:2],bank[:,[0,2]]]
    score = np.stack([r[0,1:,1:]/r[0,0,0] - np.outer(r[0,0,1:],r[0,0,1:])/r[0,0,0]**2 for r in history])
    gradient = score[:,2:,1]/(score[:,0,1]/score[:,0,0])[:,None]-score[:,2:,0]
    w = []
    for v in directions:
        gain = gradient@v
        avg = gain.mean(0)
        price = avg**3/(avg**2+2*gain.var(0)/len(history)+1e-15)
        var = v.T@score.mean(0)[2:,2:]@v
        slope = np.linalg.solve(var+2*np.diag(var.diagonal().clip(1e-8)),price)
        w.append(v@slope.clip(-.65,.65))
    return np.stack(w)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    for a,b,x,*_ in chunks(streams):
        p[a:b,:,2] += (x@w[:,0]).astype(p.dtype)
    return p


if __name__ == '__main__':
    torch.set_num_threads(2)
    train_rolling()
