"""Estimate across dates which parts of an observable morning update pay off in the afternoon."""
import sys
from functools import lru_cache
import experiment_dense_market_conditional_graph_risk_v1
import numpy as np
import torch
import experiment_dense_morning_forward_selection_v1 as forward

morning,online,peers = forward.morning,forward.online,forward.peers
ref,tower,rel,onset,stages = morning.ref,morning.tower,morning.rel,morning.onset,morning.stages
TARGETS = (2,)
ARMS = ('family_transfer','subspace_transfer','validated_channel_transfer')
OUT = morning.OUT.parent/'dense_paired_session_meta_router_v1'
STAGES = (*forward.STAGES,'cross_date_morning_to_afternoon_calibration')
D = 72


def stage_streams(day,kind):
    if day>=6:
        return forward.stage_streams(day,kind)
    p = peers.vintage.base.path.read_p(day)
    raw = onset.settled.load(day,'x')
    peers.source.network(4)
    return [raw,onset.settled.load(day,'time'),peers.decompose(raw,4,forward.both),p]


def design(streams):
    raw,grid,encoded,p = streams
    after = grid>=2401
    out = np.zeros((*p.shape[:2],D))
    if after.any():
        left,right = np.split(encoded,2,axis=2)
        views = (left-left.mean(1,keepdims=True,dtype=float),forward.readout.neutral.neutral(right,p))
        for j,z in enumerate(views):
            gram = morning.observed(raw,grid,p,z).sum(0)
            w = online.solve(gram)
            out[after,:,36*j:36*(j+1)] = z[after]*w
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


@lru_cache(maxsize=2)
def early(d):
    return moments(d)


def weights(history,k):
    rows = [early(4),early(5),*history]
    g = np.stack([q[0,1:,1:]/q[0,0,0]-np.outer(q[0,0,1:],q[0,0,1:])/q[0,0,0]**2 for q in rows])
    rhs = g[:,2:,1]/(g[:,0,1]/g[:,0,0])[:,None]-g[:,2:,0]
    risk = g[:,2:,2:]
    weights = []
    for count in (2,4,72):
        # With only a few dates, the independent units for estimating uncertainty are trading days.
        mapping = np.repeat(np.eye(count),D//count,axis=0)
        moments = mapping.T@risk@mapping
        slopes = rhs@mapping
        prior = np.full(count,.25)
        residual = slopes-moments@prior
        mean = residual.mean(0)
        reliability = mean**2/(mean**2+3*residual.var(0)/len(rows)+1e-14)
        cov = moments.mean(0)
        w = prior+np.linalg.solve(cov+3*np.diag(cov.diagonal().clip(1e-10)),mean*reliability)
        weights.append(mapping@w.clip(0,1.5))
    return np.stack(weights)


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
