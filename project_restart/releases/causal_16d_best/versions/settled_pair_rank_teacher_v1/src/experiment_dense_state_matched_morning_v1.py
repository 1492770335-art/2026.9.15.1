"""Match the current market to morning blocks before carrying a settled cross-stock update forward."""
import sys
from functools import lru_cache
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_paired_session_meta_router_v1 as base
import prepare_dense_paired_session_meta_router_reference_v1 as ref
from experiment_dense_paired_pressure_clock_v1 import pressure

tower,rel,onset,stages = base.tower,base.rel,base.onset,base.stages
OUT = base.OUT.parent/'dense_state_matched_morning_v1'
TARGETS = (2,)
ARMS = ('market_activity_match','book_and_forecast_match','outside_morning_support')
STAGES = (*base.STAGES,'state_matched_morning_blocks')
D = 12


def stage_streams(day,kind):
    raw,grid,encoded,old = base.stage_streams(day,kind)
    if day < 6:
        parent = old
    else:
        _,parent = stages.streams_with_grid(day,kind,(),ref.OUT)
    return [raw,grid,encoded,old,parent]


def descriptors(raw,m,ok,q):
    book,imp = pressure(raw,ok)
    count = ok.sum(1).clip(1)
    market = (m*ok).sum(1)/count
    return np.column_stack((((abs(m)>.003)*ok).sum(1)/count,
                            (abs(m)*ok).sum(1)/count,abs(market),
                            raw[:,:,39].mean(1),abs(book).mean((1,2)),
                            abs(imp).mean((1,2)),q[:,:,2].std(1),abs(q[:,:,2].mean(1))))


def design(streams):
    raw,grid,encoded,p,parent = streams
    out = np.zeros((*p.shape[:2],3,4))
    if not (grid>=2401).any():
        return out.reshape(*p.shape[:2],D)
    left,right = np.split(encoded,2,axis=2)
    views = [left-left.mean(1,keepdims=True,dtype=float),base.forward.readout.neutral.neutral(right,p)]
    summaries,blocks = [],[]
    code = tower.curve.codec()
    afternoon = []
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        states = descriptors(raw[a:b],m,ok,p[a:b])
        if grid[a]>=2401:
            afternoon.append((a,b,states))
            continue
        price = m.cumsum(0)
        gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
        for first in range(0,len(m)-60,120):
            t = np.arange(first,min(first+120,len(m)-60))
            good = gaps[t+61]==gaps[t]
            if good.sum()<500:
                continue
            change = price[t+60]-price[t]
            y = code[3]+code[6]*np.expm1(code[0]*change/code[6])/code[0]
            blocks.append([base.morning.audit.gram(y[good],p[a+t,:,2][good],z[a+t][good]) for z in views])
            summaries.append(states[t].mean(0))
    if len(blocks)<3:
        return out.reshape(*p.shape[:2],D)
    states = np.stack(summaries)
    grams = np.stack(blocks)
    global_w = np.stack([base.online.solve(g) for g in grams.sum(0)])
    scale = states.std(0).clip(.002)
    for a,b,features in afternoon:
        for lo in range(0,b-a,40):
            look = features[max(0,lo-119):lo+1].mean(0)
            diff = ((look-states)/scale).clip(-6,6)**2
            reg = slice(a+lo,min(a+lo+40,b))
            for j,ids in enumerate((slice(0,3),slice(3,8),slice(0,8))):
                distance = diff[:,ids].mean(1)
                if j==2:
                    # Extremely different conditions call for shrinking the inherited update.
                    co = -global_w*np.tanh(.5*np.min(distance))
                else:
                    near = np.exp(-.7*(distance-distance.min()))
                    weight = .15+.85*near
                    blended = np.tensordot(weight,grams,axes=(0,0))
                    co = np.stack([base.online.solve(g) for g in blended])-global_w
                for k,z in enumerate(views):
                    out[reg,:,j,2*k:2*k+2] = (z[reg]*co[k]).reshape(len(z[reg]),50,2,18).sum(3)
    return out.reshape(*p.shape[:2],D)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


@lru_cache(maxsize=2)
def early(d):
    return moments(d)


def weights(history,k):
    ids = np.arange(D).reshape(3,4)
    w = np.zeros((3,D))
    for j in range(3):
        w[j,ids[j]] = .25
    return stages.regularize([early(4),early(5),*history],0,w,ids)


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
