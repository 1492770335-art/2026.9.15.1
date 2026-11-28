"""Measure the contribution of directional and symmetric messages from the other 49 stocks."""
import sys
import experiment_dense_market_conditional_graph_risk_v1
import numpy as np
import torch
from torch.nn import functional as F
import experiment_dense_cross_vintage_expert_updates_v1 as vintage
import experiment_dense_side_law_repricing_v1 as source

ref, tower, rel, onset = vintage.ref, vintage.tower, vintage.rel, vintage.onset
TARGETS = (1, 2)
ARMS = ('directional_peer_messages', 'symmetric_peer_messages', 'complete_peer_messages')
STAGES = ('bid_ask_off_diagonal_attention', 'stage_revision_dynamics')
OUT = vintage.base.ROOT/'dense_peer_message_decomposition_v1'
D = 12


def readout(net, h, peer, market, volatility):
    ctx = torch.cat((h, h.flip(2), h-h.flip(2), peer, market), dim=-1)
    law = net.head(ctx).float().reshape(*h.shape[:3], 4, 6)
    low, mid, high = law[..., 3:].unbind(-1)
    means = torch.stack((-.2-F.softplus(low), .2*mid.tanh(), .2+F.softplus(high)), dim=-1)
    expected = (means*law[..., :3].softmax(-1)).sum(-1)
    move = (expected[:, :, 0]-expected[:, :, 1])*.5*volatility[:, :, None]
    return torch.stack((move[..., 0], move[..., 1],
                        .57*move[..., 2]+.43*(source.side.RATIO*move[..., 1]+move[..., 3])), dim=-1)


def side_components(net, h, logits, z, common, v, mix):
    off = logits.masked_fill(torch.eye(z.shape[1], device=z.device, dtype=torch.bool), -torch.inf)
    neutral = (z.sum(1, keepdim=True)-z)/(z.shape[1]-1)
    change = mix(off.softmax(2))-neutral
    symmetric = (change+change.flip(2))*.5
    directional = change-symmetric
    zero, direction, size, joint = [readout(net, h, neutral+d, common, v)
                                    for d in (0, directional, symmetric, change)]
    # Average the contribution of each component over both orders of insertion into the head.
    d = .5*((direction-zero)+(joint-size))
    s = .5*((size-zero)+(joint-direction))
    return torch.cat((d, s), dim=2)


@torch.inference_mode()
def decompose(raw, end, components=side_components):
    net = source.network(end)
    geo = {k: getattr(net, k).cpu().numpy() for k in source.side.GEOM_KEYS}
    features, vol, _, _ = source.side.frames(raw, geo)
    blocks = []
    for start in range(0, len(raw), 40):
        sl = slice(start, start+40)
        x = torch.from_numpy(np.stack([v[sl] for v in features], axis=2)).cuda().float()
        v = torch.from_numpy(vol[sl]).cuda()
        h = net.encoder(x)+net.stock[None, :, None, :]
        odd = h[:, :, 0]-h[:, :, 1]
        even = h.mean(2)
        logits = (net.eq(even)@net.ek(even).transpose(1, 2)+net.oq(odd)@net.ok(odd).transpose(1, 2))/6
        z = net.values(h)
        common = z.mean(1, keepdim=True).expand_as(z)
        def mix(weights):
            return torch.einsum('bij,bjsd->bisd', weights, z)
        if start == 0:
            full = readout(net, h, mix(logits.softmax(2)), common, v)
            torch.testing.assert_close(full, net(x,v)[0], rtol=1e-5, atol=1e-6)
        blocks.append(components(net, h, logits, z, common, v, mix).cpu().numpy())
    return np.concatenate(blocks)


def stage_streams(day, kind):
    grid, p = vintage.base.stages.streams_with_grid(day, kind, (), ref.OUT)
    raw = onset.settled.load(day, 'x')[:len(grid)]
    messages = decompose(raw, vintage.cutoffs(day)[1])
    return [messages, p]


def design(streams):
    messages, p = streams
    market = messages.mean(1, keepdims=True)
    x = np.concatenate((np.broadcast_to(market, messages.shape), messages-market), axis=2)
    return x.astype(float)


def weights(history, k):
    groups = (np.r_[0:3, 6:9], np.r_[3:6, 9:12], np.arange(D))
    return vintage.base.stages.regularize(history, TARGETS.index(k), np.zeros((len(ARMS), D)), groups)


def moments(day):
    return vintage.base.stages.stage_moments(sys.modules[__name__], day)


def fit_selected(history, selected):
    return vintage.base.stages.selected_weights(sys.modules[__name__], history, selected)


def train_rolling():
    vintage.base.stages.early.run_rolling(sys.modules[__name__])


def predict(streams, w):
    p = streams[-1].copy()
    p[..., 1:] += (design(streams) @ w).astype(p.dtype)
    return p


if __name__ == '__main__':
    torch.set_num_threads(2)
    train_rolling()
