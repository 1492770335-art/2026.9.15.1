"""Learn which endpoint of a quote disagreement provides the better peer anchor."""
import sys
from functools import lru_cache
import json

import experiment_dense_learned_quote_margin_messages_v1 as graph
import prepare_dense_learned_quote_margin_messages_reference_v1 as ref
import numpy as np
import torch
from torch import nn

tower, onset, rel, stages = graph.tower, graph.onset, graph.rel, graph.stages
TARGETS = graph.TARGETS
ARMS = ('receiver_calibration', 'peer_calibration', 'joint_calibration')
D = 3
RATIO = graph.RATIO
OUT = ref.OUT.parent / 'dense_asymmetric_quote_anchors_v1'
STAGES = (*ref.model.STAGES, 'asymmetric_quote_anchors')


def stage_streams(day, kind):
    end, law, _ = graph.stage_streams(day, kind)
    p = ref.read_p(day) if kind == 'rolling' else np.load(ref.OUT / f'{kind}_{day}.npy')
    return end, law, p


class AnchorNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate = nn.Sequential(nn.Linear(9, 16), nn.Tanh(), nn.Linear(16, 3))
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self, law, p):
        # Directional agreement and variance distinguish the stock whose quote
        # is being revised from its peers, even when pairwise gaps are similar.
        values = law[:, :, :, 1:, 0]
        bid, ask = values.unbind(2)
        bid_var, ask_var = law[:, :, :, 1:, 1].unbind(2)
        scale = (bid_var + ask_var + .02).sqrt()
        base = torch.stack((p[..., 1], p[..., 2], p[..., 2] - RATIO*p[..., 1]), dim=-1)
        average = (bid + ask) * .5
        discrepancy = average - base
        bid_ask = bid - ask
        relative = base - base.mean(1, keepdim=True)
        normalized = discrepancy / scale
        frame = normalized.mean(1, keepdim=True)
        horizon = p.new_tensor([-.8, 1., .3]).expand_as(base)
        features = torch.stack(((bid_var-ask_var)/(scale**2), (bid_ask/scale).abs(),
                                (bid_ask*discrepancy)/(scale**2), normalized.abs(),
                                relative*normalized/scale, normalized*frame,
                                scale/(scale.mean(1, keepdim=True)+.02) - 1,
                                normalized*normalized[..., 1:2], horizon), dim=-1)
        gates = self.gate(features.tanh()).tanh()
        local = gates[..., 0]*discrepancy + .5*gates[..., 1]*bid_ask
        precision = 1 + .85*gates[..., 2]

        # Reliable senders get more weight. Each receiver has a distinct group
        # of peers because edge affinity depends on the receiver's own quote.
        gap = graph.pair(base)
        uncertainty = (scale[:, :, None]**2 + scale[:, None, :]**2).sqrt()
        affinity = 1 / (1 + (gap.abs() + graph.pair(bid_ask).abs()) / uncertainty)
        weight = affinity * precision[:, None, :]
        peer = ((weight * graph.pair(discrepancy)).sum(2) / (12 + weight.sum(2)) -
                (affinity * graph.pair(discrepancy)).sum(2) / (12 + affinity.sum(2)))
        peer -= (weight * local[:, None, :]).sum(2) / (12 + weight.sum(2))

        basis = torch.cat((p, average), dim=2)
        basis = basis - basis.mean(1, keepdim=True)
        bt = basis.transpose(1, 2)
        u = torch.cat((local, peer), dim=2)
        u = u - u.mean(1, keepdim=True)
        u = u - basis @ torch.linalg.solve(bt@basis + .01*torch.eye(6, device=p.device), bt@u)
        return u[..., :3], u[..., 3:]


@lru_cache(maxsize=12)
def samples(day):
    _, law, p = stage_streams(day, 'rolling')
    ticks = np.arange(day % 11, len(p), 11)
    y = onset.settled.load(day, 'y')[ticks].astype(np.float32)
    x = p[ticks]
    cp, cy = x-x.mean(1,keepdims=True), y-y.mean(1,keepdims=True)
    slope = ((cy*cp).sum((0,1))/(cp**2).sum((0,1)).clip(.001)).clip(.3,3)
    error = cy/slope - cp
    target = np.stack((error[...,1],error[...,2],error[...,2]-RATIO*error[...,1]),axis=2)
    return law[ticks], x, target


def fit(end):
    dev = graph.device()
    torch.manual_seed(73291)
    law, p, y = [torch.as_tensor(np.concatenate(v),device=dev).float()
                 for v in zip(*(samples(d) for d in range(4,end)))]
    net = AnchorNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.05)
    for _ in range(3):
        for ids in torch.randperm(len(p),device=dev).split(24):
            local, peer = net(law[ids],p[ids])
            pred = local + peer
            loss = (pred.square() - 2*pred*y[ids].clamp(-3,3)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
    torch.save(net.cpu().state_dict(),OUT/f'net_{end}.pt')


@torch.inference_mode()
def design(streams):
    end, law, p = streams
    dev = graph.device()
    net = AnchorNet().to(dev).eval()
    net.load_state_dict(torch.load(OUT/f'net_{end}.pt',weights_only=True,map_location='cpu'))
    out = np.zeros((*p.shape[:2], D, 2))
    for a in range(0,len(p),40):
        sl = slice(a,a+40)
        local, peer = net(torch.as_tensor(law[sl],device=dev),torch.as_tensor(p[sl],device=dev))
        out[sl] = torch.stack((local[...,:2],peer[...,:2],(local+peer)[...,:2]),axis=2).cpu().numpy()
    return out


def moments(day):
    streams = stage_streams(day,'rolling')
    x, p, y = design(streams), streams[-1], onset.settled.load(day,'y')
    grams = []
    for j,k in enumerate(TARGETS):
        obs = np.column_stack((np.ones(len(p)*50),p[...,k].ravel(),y[...,k].ravel(),
                               x[...,j].reshape(-1,D)))
        grams.append(obs.T@obs)
    return np.stack(grams)


weights = graph.weights


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    samples.cache_clear()
    graph.data.rolling_law.cache_clear()
    for end in (6,8,12):
        fit(end)
    stages.early.run_rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        fit(16)


def predict(streams,w):
    p = streams[-1].copy()
    x = design(streams)
    for j,k in enumerate(TARGETS):
        p[...,k] += (x[...,j]@w[:,j]).astype(p.dtype)
    return p


if __name__ == '__main__':
    torch.set_num_threads(2)
    train_rolling()
