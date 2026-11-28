"""Propagate independent medium-horizon stage news through repeatable lead-lag links between names."""
from functools import lru_cache
import json
import sys
import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_term_structure_stage_news_v1 as current

prior,ref = current.prior,current.ref
tower,rel,onset,stages = prior.tower,prior.rel,prior.onset,prior.stages
TARGETS = (2,)
ARMS = ('contemporaneous_peers','leading_peers','validated_peer_response')
OUT = ref.OUT.parent/'dense_stage_news_peer_propagation_v1'
STAGES = (*prior.STAGES,'peer_propagated_medium_stage_news')
D = 12
stage_streams = current.stage_streams


@lru_cache(maxsize=1)
def geometry():
    groups = []
    for day in range(4):
        raw,grid = [onset.settled.load(day,k) for k in ('x','time')]
        gram = np.zeros((3,50,50))
        count = 0
        for _,_,move,ok in tower.src.event.sessions(raw,grid):
            t = np.arange(5,len(move)-20,5)
            path = move.cumsum(0)
            gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
            states = []
            for a,b in ((-5,0),(0,5),(5,20)):
                r = path[t+b]-path[t+a]
                good = gaps[t+b+1]==gaps[t+a]
                r = (r-(r*good).sum(1,keepdims=True)/good.sum(1,keepdims=True).clip(1))*good
                states.append(r)
            for j,z in enumerate(states):
                gram[j] += states[0].T@z
            count += len(t)
        groups.append(gram/count)
    grams = np.stack(groups)
    scale = np.sqrt(grams.mean(0)[0].diagonal().clip(1e-10))
    corr = grams/np.outer(scale,scale)
    operators = []
    for rows in (corr[::2],corr[1::2]):
        same,short,late = rows.mean(0)
        np.fill_diagonal(same,0.)
        lag = .5*(short+late/np.sqrt(3))
        directed = np.linalg.solve(3*np.eye(50)+same,lag-lag.T)
        np.fill_diagonal(directed,0.)
        operators.append((same,directed))
    def replicated(a,b):
        u,s,vt = np.linalg.svd(a,full_matrices=False)
        signed = np.diag(u.T@b@vt.T)
        w = (u[:,:10]*np.minimum(s,signed.clip(0))[:10])@vt[:10]
        np.fill_diagonal(w,0.)
        return w/max(.15,np.linalg.norm(w,ord=2))
    wa = np.stack([.5*(replicated(a,b)+replicated(b,a)) for a,b in zip(*operators)])
    return scale,wa


def design(streams,graph_parameters=None):
    grid,*sources,p = streams
    code = tower.curve.codec()
    scale,graph = geometry() if graph_parameters is None else graph_parameters
    out = np.empty((*p.shape[:2],D))
    for a,b in rel.fields.parent.sessions(grid):
        curve = tower.physical(p[a:b].astype(float),code)
        for j,(a0,b0) in enumerate(zip(sources,sources[1:])):
            diff = tower.physical(b0[a:b].astype(float),code)-tower.physical(a0[a:b].astype(float),code)
            diff -= diff.mean(1,keepdims=True)
            m,f = diff[...,1],diff[...,2]
            m = m-f*(m*f).sum(1,keepdims=True)/((f*f).sum(1,keepdims=True)+1e-8)
            news = m-prior.recurrence(m)
            smooth,lead = [(news/scale)@g*scale for g in graph]
            for h,amount in enumerate((smooth,lead,np.where(smooth*lead>0,np.sign(smooth)*np.minimum(abs(smooth),abs(lead)),0.))):
                amount -= amount.mean(1,keepdims=True)
                out[a:b,:,3*j+h] = np.exp(curve[...,2]*code[0]/code[6])*np.expm1(amount*code[0]/code[6])*code[6]/code[0]
    return out


def weights(history,k):
    cols = [np.arange(j,D,3) for j in range(3)]
    w = np.zeros((3,D))
    for j,col in enumerate(cols):
        w[j,col] = .1
    return stages.regularize(history,0,w,cols)


def moments(d):
    return stages.stage_moments(sys.modules[__name__],d)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        with np.load(OUT/'weights.npz') as f:
            w = f['w']
        scale,graph = geometry()
        np.savez(OUT/'weights.npz',w=w,stock_scale=scale,peer_graph=graph)


def predict(streams,w):
    p = streams[-1].copy()
    if isinstance(w,dict):
        change = design(streams,(w['stock_scale'],w['peer_graph']))@w['w']
    else:
        change = design(streams)@w
    p[...,2:] += change.astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
