"""Fit gains of the latent bid/ask attention channels on separate dates and test their transfer."""
import sys
from functools import lru_cache
import experiment_dense_market_conditional_graph_risk_v1
import numpy as np
import torch
import experiment_dense_peer_message_decomposition_v1 as peers

stages = peers.vintage.base.stages
ref, tower, rel, onset = peers.ref, peers.tower, peers.rel, peers.onset
TARGETS = (2,)
ARMS = ('across_date_update', 'validated_daily_updates', 'replicated_daily_updates')
OUT = peers.vintage.base.ROOT/'dense_crossday_router_derivatives_v1'
STAGES = ('four_day_frozen_side_network', 'per_date_attention_derivatives', 'stage_revision_dynamics')
CHANNELS = 36
D = CHANNELS*2


def derivatives(net, h, logits, z, common, vol, mix):
    # Only the distribution over other stocks changes. The trained self weight stays fixed.
    eye = torch.eye(z.shape[1], device=z.device, dtype=torch.bool)
    probs = logits.softmax(2)
    off = logits.masked_fill(eye, -torch.inf).softmax(2)
    peer = mix(probs)
    with torch.inference_mode(False), torch.enable_grad():
        v = peer.clone().requires_grad_(True)
        out = peers.readout(net, h.clone(), v, common.clone(), vol.clone())
        distal = out[...,2]-peers.source.side.RATIO*out[...,1]
        grad, = torch.autograd.grad(distal.sum(), v)
    g = grad.flatten(2)
    value = z.flatten(2)
    influence = g@value.transpose(1,2)
    influence = (influence-(influence*off).sum(2,keepdim=True))*off
    influence *= 1-probs.diagonal(dim1=1,dim2=2)[:,:,None]
    odd = h[:,:,0]-h[:,:,1]
    even = h.mean(2)
    qs = torch.cat((net.eq(even),net.oq(odd)),dim=2)
    ks = torch.cat((net.ek(even),net.ok(odd)),dim=2)
    return qs*(influence@ks)/6


def stage_streams(day, kind):
    if day < 6:
        p = peers.vintage.base.path.read_p(day)
    else:
        _,p = stages.streams_with_grid(day,kind,(),ref.OUT)
    raw = onset.settled.load(day,'x')[:len(p)]
    # Build parameters outside the inference-only feature extractor so autograd can use the frozen head.
    peers.source.network(4)
    return [peers.decompose(raw,4,derivatives),p]


def design(streams):
    z,p = streams
    common = z.mean(1,keepdims=True,dtype=float)
    return np.concatenate((np.broadcast_to(common,z.shape),z-common),axis=2)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


@lru_cache(maxsize=2)
def early(day):
    return moments(day)


def daily(history):
    rows = [early(4),early(5),*history]
    g = np.stack([r[0,1:,1:]/r[0,0,0]-np.outer(r[0,0,1:],r[0,0,1:])/r[0,0,0]**2 for r in rows])
    rhs = g[:,2:,1]/(g[:,0,1]/g[:,0,0])[:,None]-g[:,2:,0]
    return g[:,2:,2:], rhs


def weights(history, target):
    cov, rhs = daily(history)
    scale = cov.mean(0).diagonal().clip(1e-9)**.5
    risk = cov/np.outer(scale,scale)
    price = rhs/scale
    # Derivatives are taken at the same frozen router for every day. Independent fits share coordinates.
    solutions = np.linalg.solve(risk+4*np.eye(D),price[...,None])[...,0]
    # Reward a one-day update only for utility on all the other dates, including its variance cost.
    pay = price@solutions.T-.5*np.einsum('ki,dij,kj->dk',solutions,risk,solutions,optimize=True)
    off = ~np.eye(len(pay),dtype=bool)
    reward = (pay*off).sum(0)/(len(pay)-1)
    confidence = np.maximum(reward,0)/(.000001+np.mean(abs(pay)*off,axis=0))
    pooled = np.linalg.solve(risk.mean(0)+4*np.eye(D), price.mean(0))
    verified = (solutions*confidence[:,None]).sum(0)/max(1,confidence.sum())
    reproducible = np.mean(np.sign(solutions)==np.sign(verified),axis=0)
    replicated = verified*(2*reproducible-1).clip(0)**2
    return (np.stack((pooled,verified,replicated))/scale).clip(-.8,.8)


def fit_selected(history, selected):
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
