"""Supervise the rank network with recurrent estimates of the same contract at earlier maturities."""
from functools import lru_cache, partial
import sys
import json
sys.setrecursionlimit(max(sys.getrecursionlimit(),6000))

import experiment_dense_pair_rank_utility_graph_v1 as rank
import prepare_dense_pair_rank_utility_graph_reference_v1 as ref
from experiment_dense_settled_pearson_tail_v1 import realized
import numpy as np
import torch

graph = rank.graph
tower,onset,rel,stages = graph.tower,graph.onset,graph.rel,graph.stages
TARGETS,ARMS,D = rank.TARGETS,rank.ARMS,rank.D
OUT = ref.OUT.parent/'dense_settled_pair_rank_teacher_v1'
STAGES = (*ref.model.STAGES,'settled_pair_rank_teacher')


def stage_streams(day,kind):
    end,law,_ = graph.stage_streams(day,kind)
    p = ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return end,law,p


@lru_cache(maxsize=12)
def samples(day):
    _,law,p = stage_streams(day,'rolling')
    raw,grid,y = (onset.settled.load(day,key) for key in ('x','time','y'))
    code = tower.curve.codec()
    ticks,labels = [],[]
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        # Future quotes are training targets only. All origins, intervening cash
        # returns and teacher quotes must belong to the same training session.
        t = np.arange(day%11,b-a-60,11)
        if not len(t):
            continue
        actual = y[a+t].copy()
        cash = m.cumsum(0)
        gaps = np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        q = tower.physical(p[a:b].astype(float),code)
        for k,legs in ((1,((15,0),)),(2,((40,1),(55,0)))):
            estimate = np.zeros_like(actual[...,k],dtype=float)
            for age,h in legs:
                remaining = q[t+age,:,h]
                estimate += realized(cash[t+age]-cash[t]+remaining,k,code)/len(legs)
            horizon = (20,60)[k-1]
            valid = gaps[t+horizon+1]==gaps[t]
            actual[...,k] = np.where(valid,.5*actual[...,k]+.5*estimate,actual[...,k])
        labels.append(actual)
        ticks.append(a+t)
    sample = np.concatenate(ticks)
    return law[sample],p[sample],np.concatenate(labels)


design = partial(rank.design,output=OUT)
weights = graph.weights


def moments(day):
    streams = stage_streams(day,'rolling')
    x,p,y = design(streams),streams[-1],onset.settled.load(day,'y')
    result = []
    for j,k in enumerate(TARGETS):
        rows = np.column_stack((np.ones(len(p)*50),p[...,k].ravel(),y[...,k].ravel(),x[...,j].reshape(-1,D)))
        result.append(rows.T@rows)
    return np.stack(result)


def fit_selected(history, selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    samples.cache_clear()
    graph.data.rolling_law.cache_clear()
    for end in (6,8,12):
        rank.fit(end,training_samples=samples,output=OUT)
    stages.early.run_rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        rank.fit(16,training_samples=samples,output=OUT)


def predict(streams,w):
    p = streams[-1].copy()
    x = design(streams)
    for j,k in enumerate(TARGETS):
        p[...,k] += (x[...,j]@w[:,j]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
