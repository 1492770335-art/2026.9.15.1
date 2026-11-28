"""Train a quote graph using pairwise ordering errors at the medium and long horizons."""
from functools import lru_cache
import json
import sys

import experiment_dense_asymmetric_quote_anchors_v1 as anchors
import prepare_dense_asymmetric_quote_anchors_reference_v1 as ref
import numpy as np
import torch
from torch.nn import functional as F

graph = anchors.graph
tower,onset,rel,stages = graph.tower,graph.onset,graph.rel,graph.stages
TARGETS = graph.TARGETS
ARMS = ('rank_graph','rank_increment','late_rank_transfer')
D = 3
RATIO = graph.RATIO
OUT = ref.OUT.parent/'dense_pair_rank_utility_graph_v1'
STAGES = (*ref.model.STAGES,'pair_rank_utility_graph')


def stage_streams(day,kind):
    end,law,_ = graph.stage_streams(day,kind)
    p = ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return end,law,p


def curve(v):
    return torch.stack((v[...,1],v[...,2],v[...,2]-RATIO*v[...,1]),dim=-1)


@lru_cache(maxsize=12)
def samples(day):
    _,law,p = stage_streams(day,'rolling')
    t = np.arange(day%11,len(p),11)
    return law[t],p[t],onset.settled.load(day,'y')[t].astype(np.float32)


def fit(end, *, training_samples=samples, output=OUT):
    dev=graph.device()
    torch.manual_seed(58379)
    law,p,y=[torch.as_tensor(np.concatenate(v),device=dev).float()
             for v in zip(*(training_samples(d) for d in range(4,end)))]
    net=graph.MessageNet().to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.06)
    for _ in range(4):
        for ids in torch.randperm(len(p),device=dev).split(20):
            value,_=net(law[ids],p[ids])
            base=curve(p[ids])
            truth=curve(y[ids])
            seen=graph.pair(base)
            actual=graph.pair(truth)
            # Relative outcomes near zero have uncertain ordering. Their soft
            # targets avoid treating a one-tick win like a large price move.
            uncertainty=truth.std(1)[:,None,None,:]+.04
            soft=(actual/(.45*uncertainty)).sigmoid()
            scale=base.std(1)[:,None,None,:]+.03
            logits=(seen+graph.pair(value))/scale
            rank=F.binary_cross_entropy_with_logits(logits,soft,reduction='none')
            utility=(.5+(actual.abs()/uncertainty).clamp(max=2.5)) / (1+.4*(seen/scale).abs())
            target_weights=p.new_tensor([.65,1.4,1.])
            loss=(rank*utility*target_weights).mean()+.03*value.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
    torch.save(net.cpu().state_dict(),output/f'net_{end}.pt')


@torch.inference_mode()
def design(streams, *, output=OUT):
    end,law,p=streams
    dev=graph.device()
    net=graph.MessageNet().to(dev).eval()
    net.load_state_dict(torch.load(output/f'net_{end}.pt',map_location='cpu',weights_only=True))
    out=np.zeros((*p.shape[:2],D,2))
    for start in range(0,len(p),32):
        sl=slice(start,start+32)
        v,u=net(torch.as_tensor(law[sl],device=dev),torch.as_tensor(p[sl],device=dev))
        transferred=torch.stack(((v[...,1]-v[...,2])/RATIO,v[...,2]+RATIO*v[...,0]),dim=-1)
        out[sl]=torch.stack((v[...,:2],u[...,:2],transferred),dim=2).cpu().numpy()
    return out


def moments(day):
    streams=stage_streams(day,'rolling')
    x,p,y=design(streams),streams[-1],onset.settled.load(day,'y')
    gram=[]
    for j,k in enumerate(TARGETS):
        obs=np.column_stack((np.ones(len(p)*50),p[...,k].ravel(),y[...,k].ravel(),
                             x[...,j].reshape(-1,D)))
        gram.append(obs.T@obs)
    return np.stack(gram)


weights=graph.weights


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
    p=streams[-1].copy()
    x=design(streams)
    for j,k in enumerate(TARGETS):
        p[...,k]+=(x[...,j]@w[:,j]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
