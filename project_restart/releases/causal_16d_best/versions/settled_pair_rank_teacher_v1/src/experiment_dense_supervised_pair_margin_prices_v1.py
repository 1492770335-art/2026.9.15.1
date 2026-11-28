"""Estimate the price of a peer-margin revision from out-of-fold outcomes of similar quote disagreements."""
from functools import lru_cache
import json
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_quote_margin_graph_v1 as graph
import prepare_dense_joint_pair_margin_revisions_reference_v1 as ref

tower,onset,rel,stages=graph.tower,graph.onset,graph.rel,graph.stages
TARGETS=(2,)
ARMS=('agreement_by_distance','agreement_by_risk','cross_horizon_agreement')
D=6
OUT=ref.OUT.parent/'dense_supervised_pair_margin_prices_v1'
STAGES=(*ref.model.STAGES,'supervised_pair_margin_prices')


def cutoff(day):
    return 4 if day<6 else 6 if day<8 else 8 if day<12 else 12 if day<16 else 16


@torch.inference_mode()
def laws(raw,end):
    law=graph.parent.quote.law
    net=law.network(end)
    dev=next(net.parameters()).device
    geo={k:getattr(net,k).cpu().numpy() for k in law.side.GEOM_KEYS}
    xx,vol,_,_=law.side.frames(raw,geo)
    chunks=[]
    for start in range(0,len(raw),40):
        sl=slice(start,start+40)
        inputs=torch.as_tensor(np.stack((xx[0][sl],xx[1][sl]),2),device=dev).float()
        v=torch.as_tensor(vol[sl],device=dev)
        _,_,logits,means=net(inputs,v)
        p=logits.softmax(-1)
        means=means*v[:,:,None,None,None]
        mu=(means*p).sum(-1)
        var=((means-mu[...,None]).square()*p).sum(-1)
        mu[:,:,1]*=-1
        chunks.append(torch.stack((mu,var),axis=-1).cpu().numpy())
    return np.concatenate(chunks)


@lru_cache(maxsize=12)
def rolling_law(day):
    return laws(onset.settled.load(day,'x'),cutoff(day))


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    law=rolling_law(day) if kind=='rolling' else laws(onset.settled.load(day,'x')[:len(p)],cutoff(day))
    return cutoff(day),law,p


def gap(x):
    return x[:,:,None]-x[:,None,:]


def inputs(law,p,j):
    ratio=graph.parent.quote.law.side.RATIO
    h=(2,3)[j]
    curr=p[...,2]-j*ratio*p[...,1]
    other=(3,2)[j]
    mu=law[:,:,:,h,0]
    base=gap(curr)
    delta=gap(mu.mean(2))-base
    diff=gap(mu[:,:,0]-mu[:,:,1])
    var=law[:,:,:,h,1].mean(2)
    risk=np.sqrt(var[:,:,None]+var[:,None,:]+.015)
    alt=gap(law[:,:,:,other,0].mean(2)-p[...,2]+(1-j)*ratio*p[...,1])
    confirm=delta**2/(delta**2+.25*diff**2+.005*risk**2+.0001)
    distance=np.abs(base)/(np.abs(base)+.4*risk)
    unequal=abs(var[:,:,None]-var[:,None,:])/(risk*risk)
    timing=.5+.5*np.tanh(3*delta/risk)*np.tanh(3*alt/risk)
    return delta,1/(1+(abs(diff)+.6*abs(base))/risk),((confirm,distance),(confirm,unequal),(confirm,timing))


def membership(pair):
    a,b=pair
    return np.stack(((1-a)*(1-b),a*(1-b),(1-a)*b,a*b),axis=-1)


@lru_cache(maxsize=12)
def stats(day):
    end,law,p=stage_streams(day,'rolling')
    t=np.arange(day%11,len(p),11)
    y=onset.settled.load(day,'y')[t].astype(float)
    p=p[t].astype(float)
    law=law[t]
    pred=p-p.mean(1,keepdims=True)
    real=y-y.mean(1,keepdims=True)
    beta=((pred*real).sum((0,1))/(pred**2).sum((0,1)).clip(1e-7)).clip(.3,3)
    out=np.zeros((2,3,4,2))
    for start in range(0,len(t),40):
        sl=slice(start,start+40)
        for j in (0,1):
            delta,confidence,parts=inputs(law[sl],p[sl],j)
            err=real[sl,:,2]/beta[2]-pred[sl,:,2]
            if j:
                err-=graph.parent.quote.law.side.RATIO*(real[sl,:,1]/beta[1]-pred[sl,:,1])
            prod=delta*gap(err)*confidence
            var=delta**2*confidence
            for k,part in enumerate(parts):
                weights=membership(part).reshape(-1,4)
                out[j,k,:,0]+=prod.ravel()@weights
                out[j,k,:,1]+=var.ravel()@weights
    return out


def fit(end):
    values=np.stack([stats(d) for d in range(4,end)])
    cross,var=values[...,0],values[...,1]
    base=cross.sum(-1,keepdims=True)/var.sum(-1,keepdims=True).clip(1.)
    # The global blend has already been priced. Keep condition-specific price differences.
    grad=cross-base*var
    mu=grad.mean(0)
    stable=mu**3/(mu**2+2*grad.var(0)/len(values)+1e-10)
    coeff=stable/(var.mean(0)+.08*var.mean(0).sum(-1,keepdims=True)).clip(1.)
    np.save(OUT/f'prices_{end}.npy',coeff.clip(-1.5,1.5))


def design(streams):
    end,law,p=streams
    coef=np.load(OUT/f'prices_{end}.npy')
    out=np.zeros((*p.shape[:2],D))
    eye=np.eye(50)
    for start in range(0,len(p),40):
        sl=slice(start,start+40)
        curve=p[sl].astype(float)
        for j in (0,1):
            delta,confidence,parts=inputs(law[sl],curve,j)
            rhs=np.stack([(confidence*delta*(membership(part)@coef[j,k])).sum(2)
                          for k,part in enumerate(parts)],axis=2)
            lap=eye*(12.+confidence.sum(2))[...,None]-confidence
            z=np.linalg.solve(lap,rhs)
            expert=law[sl,:,:,(2,3)[j],0].mean(2)
            basis=np.concatenate((curve,expert[...,None]),axis=2)
            basis-=basis.mean(1,keepdims=True)
            tr=basis.transpose(0,2,1)
            out[sl,:,j::2]=z-basis@np.linalg.solve(tr@basis+.002*np.eye(4),tr@z)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


weights=graph.weights


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    stats.cache_clear()
    rolling_law.cache_clear()
    graph.parent.quote.law.network.cache_clear()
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
