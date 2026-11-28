"""Adapt the side network's directional probabilities and conditional sizes using settled morning quotes."""
import sys
import experiment_dense_market_conditional_graph_risk_v1
import numpy as np
import torch
import experiment_dense_neutral_morning_router_v1 as neutral

morning,online = neutral.morning,neutral.online
peers = morning.router.peers
ref,tower,rel,onset,stages = morning.ref,morning.tower,morning.rel,morning.onset,morning.stages
TARGETS = (2,)
ARMS = ('direction_probability','conditional_size','both_readouts')
OUT = morning.OUT.parent/'dense_morning_quote_readout_v1'
STAGES = ('four_day_bid_ask_model','settled_morning_probability_and_size')
D = 3
# Fixed orthogonal projection keeps the adaptation small relative to one morning of observations.
AXES = np.linalg.qr(np.random.default_rng(59102).normal(size=(100,18)))[0].astype(np.float32)


def features(net,h,logits,z,common,vol,mix):
    peer = mix(logits.softmax(2))
    ctx = torch.cat((h,h.flip(2),h-h.flip(2),peer,common),dim=-1)
    hidden = net.head[:4](ctx)
    basis = hidden@torch.from_numpy(AXES).to(z.device)
    law = net.head[4](hidden).reshape(*h.shape[:3],4,6)
    prob = law[..., :3].softmax(-1)
    low,mid,high = law[...,3:].unbind(-1)
    means = torch.stack((-.2-torch.nn.functional.softplus(low),.2*mid.tanh(),.2+torch.nn.functional.softplus(high)),dim=-1)
    expected = (prob*means).sum(-1,keepdim=True)
    centered = (means-expected)*prob
    direction = centered[...,2]-centered[...,0]
    severity = prob[...,0]*low.sigmoid()+prob[...,2]*high.sigmoid()
    parts = []
    for coeff in (direction,severity):
        # The near-horizon head stays fixed when adjusting the far and distal components.
        slope = (.57*coeff[...,2]+.43*coeff[...,3])[...,None]*basis
        parts.append(.5*(slope[:,:,0]-slope[:,:,1])*vol[...,None])
    return torch.cat(parts,dim=2)


def stage_streams(day,kind):
    _,p = stages.streams_with_grid(day,kind,(),ref.OUT)
    raw = onset.settled.load(day,'x')[:len(p)]
    grid = onset.settled.load(day,'time')[:len(p)]
    return [raw,grid,peers.decompose(raw,4,features),p]


def design(streams):
    raw,grid,latent,p = streams
    after = grid>=2401
    out = np.zeros((*p.shape[:2],D))
    if not after.any():
        return out
    z = neutral.neutral(latent,p)
    gram = morning.observed(raw,grid,p,z).sum(0)
    for j,ids in enumerate((np.arange(18),np.arange(18,36),np.arange(36))):
        index = np.r_[0:3,ids+3]
        w = online.solve(gram[np.ix_(index,index)])
        out[after,:,j] = z[after][:,:,ids]@w
    return out


def weights(history,k):
    return .5*np.eye(D)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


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
