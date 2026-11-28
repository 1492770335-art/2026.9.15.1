"""Predict late mark errors with a signed direction channel and a separate magnitude-dependent gate."""
import json
import sys
from functools import lru_cache
import numpy as np
import torch
from torch import nn
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_deferred_mark_gru_v1 as gru
import prepare_dense_deferred_gru_static_history_reference_v1 as ref

tower,rel,onset,stages=gru.tower,gru.rel,gru.onset,gru.stages
TARGETS=(2,)
ARMS=('signed_marks','signed_full_error','replicated_mark_direction')
D=3
OUT=ref.OUT.parent/'dense_signed_mark_gates_v1'
STAGES=(*ref.model.STAGES,'signed_mark_gates')


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    end=6 if day<8 else 8 if day<12 else 12 if day<16 else 16
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[end,p]


class SignedMarkNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.direction=nn.Linear(n,40,bias=False)
        self.gate=nn.Sequential(nn.Linear(2*n,32),nn.SiLU(),nn.Linear(32,40),nn.Sigmoid())
        self.read=nn.Linear(40,3,bias=False)

    def forward(self,x):
        mag=x.abs()
        market=mag.mean(1,keepdim=True).expand_as(mag)
        g=self.gate(torch.cat((mag,market),axis=2))
        z=self.read(self.direction(x).tanh()*g)
        return z-z.mean(1,keepdim=True)


def chunks(streams):
    raw,grid,_,p=streams
    code=tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        v=gru.base.features(q,raw[a:b],cash)
        cols=np.array([[41,42],[50,51],[54,55]])
        book=np.tanh(.6*np.arcsinh(raw[a:b,:,cols].astype(float)))
        spread=book[...,0]-book[...,1]
        spread-=spread.mean(1,keepdims=True)
        x=np.concatenate((v[:,:,:9],v[:,:,15:18],spread,spread-stages.moving(spread,24)),axis=2)
        yield a,b,x.astype(np.float32),q,cash,gap


@lru_cache(maxsize=12)
def samples(d):
    out=[]
    for a,b,x,q,cash,gap in chunks(stage_streams(d,'rolling')):
        t=np.arange(d%5,len(q)-60,5)
        good=gap[t+61]==gap[t]
        use=good.sum(1)>=25
        t,good=t[use],good[use]
        y=gru.base.realized(q,cash,t)
        y-=(y*good[...,None]).sum(1,keepdims=True)/good.sum(1,keepdims=True)[...,None]
        out.append((x[t],y.astype(np.float32),good))
    return out


def fit(end):
    dev=gru.device()
    torch.manual_seed(83504)
    obs=[v for d in range(4,end) for v in samples(d)]
    x,y,mask=[torch.as_tensor(np.concatenate(z),device=dev) for z in zip(*obs)]
    scale=((y.square()*mask[...,None]).sum((0,1))/mask.sum()).sqrt().clamp_min(.01)
    net=SignedMarkNet(x.shape[-1]).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.0015,weight_decay=.06)
    for _ in range(4):
        for ids in torch.randperm(len(x),device=dev).split(64):
            err=(net(x[ids])-(y[ids]/scale).clamp(-6,6))*mask[ids,:,None]
            full=(err*scale).sum(2)/scale.norm()
            loss=(err.square().sum()/3+.65*full.square().sum())/mask[ids].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    torch.save(dict(width=x.shape[-1],state=net.cpu().state_dict(),scale=scale.cpu()),OUT/f'net_{end}.pt')


@torch.inference_mode()
def design(streams):
    *_,end,p=streams
    saved=torch.load(OUT/f'net_{end}.pt',map_location='cpu',weights_only=True)
    net=SignedMarkNet(saved['width']).eval()
    net.load_state_dict(saved['state'])
    out=np.zeros((*p.shape[:2],3))
    for a,b,x,q,cash,gap in chunks(streams):
        for t in range(0,len(x),96):
            v=(net(torch.from_numpy(x[t:t+96]))*saved['scale']).numpy().astype(float)
            left,right=v[...,0],v[...,1]
            consensus=np.sign(left)*np.minimum(abs(left),abs(right))*(left*right>0)
            z=np.stack((left+right,v.sum(2),2*consensus),axis=2)
            out[a+t:min(a+t+96,b)]=z-z.mean(1,keepdims=True)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


weights=gru.weights


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    samples.cache_clear()
    for end in (6,8,12):
        fit(end)
    stages.early.run_rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        fit(16)


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
