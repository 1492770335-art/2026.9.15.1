"""Separate the probability and severity contributions hidden inside a frozen bid/ask network."""
from functools import lru_cache
import sys

import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_bid_ask_side_network_v1 as side
import experiment_dense_stage_revision_dynamics_v1 as stages
import prepare_dense_stage_revision_dynamics_reference_v1 as ref

ROOT,tower,rel,onset = stages.ROOT,stages.tower,stages.rel,stages.onset
STAGES = ('bid_ask_side_network_v1','stage_revision_dynamics')
TARGETS = (1,2)
ARMS = ('event_frequency_severity','direct_distal_disagreement','asymmetric_quote_uncertainty')
OUT = ROOT/'dense_side_law_repricing_v1'
FIELDS = 16
D = 2*FIELDS


@lru_cache(maxsize=4)
def network(end):
    state = torch.load(side.OUT/f'net_{end}.pth',map_location='cpu',weights_only=True)
    net = side.SideNet(state['encoder.0.weight'].shape[1])
    net.load_state_dict(state)
    return net.cuda().eval()


@torch.inference_mode()
def law(raw,end):
    net = network(end)
    g = {k:getattr(net,k).cpu().numpy() for k in side.GEOM_KEYS}
    xx,vol,_,_ = side.frames(raw,g)
    out = []
    for start in range(0,len(raw),40):
        sl = slice(start,start+40)
        x = torch.from_numpy(np.stack((xx[0][sl],xx[1][sl]),axis=2)).cuda().float()
        v = torch.from_numpy(vol[sl]).cuda()
        p,expected,logits,mean = net(x,v)
        prob = logits.softmax(-1)
        mbar = mean.mean(2)
        pbar = prob.mean(2)
        freq = ((prob[:,:,0]-prob[:,:,1])*mbar).sum(-1)*.5*v[:,:,None]
        severity = ((mean[:,:,0]-mean[:,:,1])*pbar).sum(-1)*.5*v[:,:,None]
        mid = (expected[:,:,0]-expected[:,:,1])*.5*v[:,:,None]
        torch.testing.assert_close(freq+severity,mid,rtol=1.e-4,atol=1.e-5)
        centered = mean-expected[...,None]
        var = (prob*centered.square()).sum(-1)
        skew = (prob*centered.pow(3)).sum(-1)/(var+.05)
        skewdiff = (skew[:,:,0]-skew[:,:,1])*.5*v[:,:,None]
        riskdiff = (var[:,:,0].sqrt()-var[:,:,1].sqrt())*.5*v[:,:,None]
        gap = mid[...,2]-(side.RATIO*mid[...,1]+mid[...,3])
        terms = torch.cat((p,freq-severity,gap[...,None],skewdiff,riskdiff),dim=-1)
        out.append(terms.cpu().numpy())
    return np.concatenate(out)


@lru_cache(maxsize=10)
def rolling_law(day):
    end = 4 if day<8 else 8 if day<12 else 12 if day<14 else 14
    raw = onset.settled.load(day,'x')
    features = law(raw,end)
    if day>=8:
        path = side.OUT/f'side_{day}.npy'
        if not path.exists():
            path = side.OUT.parent/'architecture_family_portfolio_v1'/f'{side.OUT.name}_{day}.npy'
        np.testing.assert_allclose(features[...,:3],np.load(path),rtol=0,atol=1e-4)
    return features


def stage_streams(d,kind):
    grid,p = stages.streams_with_grid(d,kind,(),ref.OUT)
    features = rolling_law(d) if kind=='rolling' else law(onset.settled.load(d,'x')[:len(grid)],16)
    return [grid,features,p]


def design(streams):
    grid,features,p = streams
    x = features.astype(float)
    common = x.mean(1,keepdims=True)
    # Remove date-varying common intercepts using observations available at issue.
    market = np.empty_like(common)
    for a,b in rel.fields.parent.sessions(grid):
        market[a:b] = common[a:b]-stages.moving(common[a:b],240)
    return np.concatenate((np.broadcast_to(market,x.shape),x-common),axis=2)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def weights(history,k):
    i = TARGETS.index(k)
    gram = np.stack([s[i] for s in history])
    cov = gram[:,1:,1:]/gram[:,:1,:1]-gram[:,0,1:,None]*gram[:,None,0,1:]/gram[:,:1,:1]**2
    avg = cov.mean(0)
    risk = avg[2:,2:]
    payoff = cov[:,2:,1]/(cov[:,0,1]/cov[:,0,0])[:,None]-cov[:,2:,0]
    w = np.zeros((3,D))
    ctrl = np.r_[0:3,FIELDS:FIELDS+3]
    for arm,base_ids in enumerate((np.arange(3,7),np.array([7]),np.arange(8,16))):
        ids = np.r_[base_ids,base_ids+FIELDS]
        proj = np.eye(D)[:,ids]
        g = risk[np.ix_(ctrl,ctrl)]
        proj[ctrl] = -np.linalg.solve(g+.04*np.diag(g.diagonal().clip(1e-7)),risk[np.ix_(ctrl,ids)])
        target = payoff@proj
        mu = target.mean(0)
        stable = mu**3/(mu**2+4*target.var(0)/len(gram)+1e-14)
        g = proj.T@risk@proj
        w[arm] = proj@np.linalg.solve(g+3*np.diag(g.diagonal().clip(1e-7)),stable)
    return w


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
