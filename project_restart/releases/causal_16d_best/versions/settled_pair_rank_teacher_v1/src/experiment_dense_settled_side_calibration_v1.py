"""Calibrate bid/ask event frequencies and conditional severities after past quotes mature."""
from functools import lru_cache
import sys

import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_side_law_repricing_v1 as source

stages,tower,rel,onset,ref,side = source.stages,source.tower,source.rel,source.onset,source.ref,source.side
ROOT,STAGES,TARGETS = source.ROOT,source.STAGES,source.TARGETS
OUT = ROOT/'dense_settled_side_calibration_v1'
ARMS = ('conditional_frequencies','conditional_severities','replicated_corrections')
SHAPE = (2,3,3)
D = int(np.prod(SHAPE))
GROUPS = np.random.default_rng(67813).permutation(50).reshape(2,25)


@torch.inference_mode()
def law(raw,end):
    net = source.network(end)
    geo = {k:getattr(net,k).cpu().numpy() for k in side.GEOM_KEYS}
    xx,vol,spread,tick = side.frames(raw,geo)
    probs,means = [],[]
    for start in range(0,len(raw),40):
        sl = slice(start,start+40)
        x = torch.from_numpy(np.stack((xx[0][sl],xx[1][sl]),axis=2)).cuda().float()
        _,_,logits,mu = net(x,torch.from_numpy(vol[sl]).cuda())
        probs.append(logits.softmax(-1).cpu().numpy())
        means.append(mu.cpu().numpy())
    return np.concatenate(probs),np.concatenate(means),vol,spread,tick


def realised(move,ok,vol,spread,tick,code,j):
    h = (5,20,60,60)[j]
    t = np.arange(len(move))
    old = (t-h).clip(0)
    path = move.cumsum(0)
    gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
    def side_marks(k):
        end = (old+(5,20,60)[k]).clip(max=len(t)-1)
        # Only settled rows are used; never inspect a later tick at the opening warmup.
        end = np.minimum(end,t)
        cash = path[end]-path[old]
        mid = code[1+k]+code[4+k]*np.expm1(code[0]*cash/code[-1])/code[0]
        width = (spread[end]-spread[old])*tick[old]*side.phase.inn.SCALE[k]
        return np.stack((mid-width,-mid-width),axis=2)/vol[old,:,None]
    y = side_marks(min(j,2))
    if j==3:
        y -= side.RATIO*side_marks(1)
    valid = (gaps[t+1]==gaps[old])&(t[:,None]>=h)
    return old,y,valid


def updates(prob,mu,old,observed,good,vol):
    classes = (observed>.20).astype(int)-(observed<-.20).astype(int)+1
    exact = np.eye(3)[classes]
    past = prob[old]
    error = (observed[...,None]-mu[old]).clip(-3,3)
    out = np.zeros((*vol.shape,3))
    rates = []
    for ids in GROUPS:
        mask = good[:,ids,None,None]
        # Aggregate both quote sides to estimate the directional symmetry shared across stocks.
        realized = (exact[:,ids]*mask).mean((1,2))
        issued = (past[:,ids]*mask).mean((1,2))
        freq = stages.moving(realized-issued,320)/(stages.moving(issued,320)+.12)
        severity = stages.moving((exact[:,ids]*error[:,ids]*mask).mean((1,2)),320)
        severity /= stages.moving(realized,320)+.12
        rates.append((np.clip(freq,-.7,.7),np.clip(severity,-1.,1.)))
    for i,ids in enumerate(GROUPS):
        p,m = prob[:,ids],mu[:,ids]
        def value(r):
            f,s = r
            new_prob = p*(1+f[:,None,None,:])
            new_prob /= new_prob.sum(3,keepdims=True)
            freq = ((new_prob-p)*m).sum(3)
            sev = (p*s[:,None,None,:]).sum(3)
            return np.stack((freq[:,:,0]-freq[:,:,1],sev[:,:,0]-sev[:,:,1]),2)*.5*vol[:,ids,None]
        peer = value(rates[1-i])
        own = value(rates[i])
        shared = np.where(own*peer>0,np.sign(peer)*np.minimum(abs(peer),abs(own)),0.)
        out[:,ids,:2] = peer
        out[:,ids,2] = shared.sum(2)
    return out


def compute(raw,grid,end):
    prob,mu,vol,spread,tick = law(raw,end)
    feats = np.empty((len(grid),50,3,3))
    code = tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        pieces = []
        for j in range(4):
            old,y,valid = realised(m,ok,vol[a:b],spread[a:b],tick[a:b],code,j)
            pieces.append(updates(prob[a:b,:,:,j],mu[a:b,:,:,j],old,y,valid,vol[a:b]))
        feats[a:b,:,:,0] = pieces[1]
        feats[a:b,:,:,1] = .57*pieces[2]+.43*(side.RATIO*pieces[1]+pieces[3])
        feats[a:b,:,:,2] = pieces[0]
    return feats.astype(np.float32)


@lru_cache(maxsize=10)
def rolling(day):
    end = 4 if day<8 else 8 if day<12 else 12 if day<14 else 14
    return compute(onset.settled.load(day,'x'),onset.settled.load(day,'time'),end)


def stage_streams(d,kind):
    grid,p = stages.streams_with_grid(d,kind,(),ref.OUT)
    z = rolling(d) if kind=='rolling' else compute(onset.settled.load(d,'x')[:len(p)],grid,16)
    return [grid,z,p]


def design(streams):
    grid,z,_ = streams
    common = z.mean(1,keepdims=True,dtype=float)
    x = np.stack((np.broadcast_to(common,z.shape),z-common),axis=2)
    return x.reshape(len(z),50,D)


def weights(history,k):
    i = TARGETS.index(k)
    ids = np.arange(D).reshape(SHAPE)
    w = np.zeros((3,D))
    allowed = []
    for j in range(3):
        w[j,ids[:,j,i]] = .16
        allowed.append(ids[:,j,:].ravel())
    return stages.regularize(history,i,w,allowed)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    p[...,1:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
