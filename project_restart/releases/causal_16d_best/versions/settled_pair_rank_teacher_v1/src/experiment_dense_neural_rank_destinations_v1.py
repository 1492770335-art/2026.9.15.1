"""Use a cross-fitted neural transition model to price future settlement errors from past forecast states."""
from functools import lru_cache
import json
import sys
import numpy as np
import torch
from torch import nn

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_soft_rank_transition_v1 as soft
import prepare_dense_soft_rank_transition_reference_v1 as ref

tower,rel,onset,stages=soft.tower,soft.rel,soft.onset,soft.stages
TARGETS=(2,)
ARMS=('neural_destination','neural_above_intraday_table','adjusted_for_recent_destinations')
D=6
STAGES=(*ref.model.STAGES,'neural_rank_destinations')
OUT=ref.OUT.parent/'dense_neural_rank_destinations_v1'


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    end=6 if day<8 else 8 if day<12 else 12 if day<16 else 16
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[end,p]


def context(q,raw):
    parts=np.diff(q,axis=2,prepend=0.)
    mean=parts.mean(1,keepdims=True)
    scale=parts.std(1,keepdims=True)+.025
    x=np.tanh((parts-mean)/scale)
    slow=stages.moving(x,40)
    delta=x-stages.moving(x,5)
    book=np.tanh(.65*np.arcsinh(raw[:,:,[7,14,23,39,64,75]].astype(float)))
    book-=book.mean(1,keepdims=True)
    common=np.broadcast_to(np.tanh(mean/scale),x.shape)
    return np.concatenate((x,slow,delta,book,common),axis=2).astype(np.float32)


@lru_cache(maxsize=12)
def samples(day):
    raw,grid,_,p=stage_streams(day,'rolling')
    code=tower.curve.codec()
    xs,ys=[],[]
    for a,b,_,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        cells=soft.memberships(q)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        t=np.arange(day%10,len(q)-40,10)
        use=gap[t+41]==gap[t]
        xs.append(context(q,raw[a:b])[t][use])
        ys.append(np.stack((cells[t+20],cells[t+40]),axis=2)[use].astype(np.float32))
    return np.concatenate(xs),np.concatenate(ys)


def fit_net(end):
    torch.manual_seed(76109)
    rows=[samples(d) for d in range(4,end)]
    x,y=[torch.from_numpy(np.concatenate(z)) for z in zip(*rows)]
    net=nn.Sequential(nn.Linear(x.shape[1],48),nn.Tanh(),nn.Linear(48,64))
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.03)
    for _ in range(4):
        for idx in torch.randperm(len(x)).split(1536):
            logits=net(x[idx]).reshape(-1,2,2,16)
            loss=-(y[idx]*logits.log_softmax(-1)).sum(-1).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    path=OUT/f'net_{end}.npz'
    np.savez(path,**{key:v.detach().numpy() for key,v in net.state_dict().items()})
    print('fitted transition network through day',end, 'origins',len(x),flush=True)


def probabilities(x,params):
    hidden=np.tanh(x@params['0.weight'].T+params['0.bias'])
    z=(hidden@params['2.weight'].T+params['2.bias']).reshape(len(x),50,2,2,16)
    prob=np.exp(z-z.max(-1,keepdims=True))
    return prob/prob.sum(-1,keepdims=True)


def design(streams):
    raw,grid,end,p=streams
    out=np.zeros((*p.shape[:2],D))
    code=tower.curve.codec()
    with np.load(OUT/f'net_{end}.npz') as saved:
        params=dict(saved)
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        cells=soft.memberships(q)
        prob=probabilities(context(q,raw[a:b]),params)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        observed=np.zeros((2,2,16,16))
        expected=np.zeros_like(observed)
        settled=np.zeros((2,16,2))
        for t in range(0,len(q),5):
            decay=np.exp(-5/600.)
            observed*=decay
            expected*=decay
            settled*=decay
            u=t-15
            if u>=0:
                good=gap[t+1]==gap[u]
                if good.sum()>=25:
                    err=cash[t]-cash[u]+q[t,:,0]-q[u,:,1]
                    err=(err[good]-err[good].mean()).clip(-3,3)
                    settled[...,0]+=np.einsum('sji,s->ji',cells[u,good],err)
                    settled[...,1]+=cells[u,good].sum(0)
            for leg,h in enumerate((20,40)):
                s=t-h
                if s<0:
                    continue
                good=gap[t+1]==gap[s]
                left=cells[s,good].transpose(1,2,0)
                observed[leg]+=left@cells[t,good].transpose(1,0,2)
                expected[leg]+=left@prob[s,good,leg].transpose(1,0,2)
            cash_rate=settled[...,0]/(settled[...,1]+120)
            counts=observed.sum(-1,keepdims=True)
            calibrated=(observed-expected)/(counts+100)
            direct=np.einsum('tslji,ji->tsj',prob[t:t+5],cash_rate)
            table=(observed+1)/(counts+16)
            online=np.einsum('tsjx,ljxy,jy->tsj',cells[t:t+5],table,cash_rate)
            adjust=np.einsum('tsjx,ljxy,jy->tsj',cells[t:t+5],calibrated,cash_rate)
            z=np.concatenate((direct,direct-online,direct+adjust),axis=2)
            out[a+t:min(a+t+5,b)]=z-z.mean(1,keepdims=True)
    return out


def weights(history,k):
    return stages.regularize(history,0,np.zeros((3,D)),np.arange(D).reshape(3,2))


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    for end in (6,8,12):
        fit_net(end)
    stages.early.run_rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        fit_net(16)


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
