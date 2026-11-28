"""Separate how often a stock beats its peers from how large the gain is in the quote network."""
import sys

import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_feasible_quote_pairs_v1 as quote
import prepare_dense_shared_stock_field_subspace_reference_v1 as ref

tower,onset,rel,stages=ref.model.tower,ref.model.onset,ref.model.rel,ref.model.stages
TARGETS=(2,)
ARMS=('frequency_and_size','shared_market_shocks','both_quote_sides')
D=6
OUT=ref.OUT.parent/'dense_quote_pair_payoff_law_v1'
STAGES=(*ref.model.STAGES,'quote_pair_payoff_law')


def stage_streams(day,kind):
    raw,grid,end,_=quote.stage_streams(day,kind)
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return raw,grid,end,p


def split_payoff(mass,diff,pos):
    positive=(mass*pos).sum((-1,-2)).clamp(.0001,.9999)
    mean=(mass*diff).sum((-1,-2))
    wins=(mass*diff*pos).sum((-1,-2))
    typical=.5*(wins/positive-(mean-wins)/(1-positive))
    freq=(2*positive-1)*typical
    return freq,mean-freq


def components(prob,levels,rho):
    # Outcomes run from negative to positive for both sides after orienting the ask.
    mean=(prob*levels).sum(-1)
    var=(prob*(levels-mean[...,None]).square()).sum(-1)
    scale=(var[:,:,None]+var[:,None,:]+.01).sqrt()
    delta=levels[:,:,None,:,None]-levels[:,None,:,None,:]
    pos=torch.sigmoid(delta/(.22*scale[...,None,None]+.015))
    a,b=prob[:,:,None,:,None],prob[:,None,:,None,:]
    independent=a*b
    hi=a.cumsum(-2)
    hj=b.cumsum(-1)
    lo=hi-a
    lj=hj-b
    same=(torch.minimum(hi,hj)-torch.maximum(lo,lj)).clamp_min(0)
    opposite=(torch.minimum(hi,1-lj)-torch.maximum(lo,1-hj)).clamp_min(0)
    weight=rho.abs()[None,:,:,None,None]
    joint=(1-weight)*independent+weight*torch.where(rho[None,:,:,None,None]>=0,same,opposite)
    freq,size=split_payoff(independent,delta,pos)
    corr,_=split_payoff(joint,delta,pos)
    return freq,size,corr-freq


@torch.inference_mode()
def design(streams):
    raw,grid,end,p=streams
    net=quote.law.network(end)
    device=next(net.parameters()).device
    geo={k:getattr(net,k).cpu().numpy() for k in quote.law.side.GEOM_KEYS}
    xx,vol,_,_=quote.law.side.frames(raw,geo)
    out=np.zeros((*p.shape[:2],D))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        cov=np.eye(50)*.004
        cash=m.cumsum(0)
        gaps=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        for t in range(0,len(m),40):
            if t:
                s=np.arange(t-35,t+1,5)
                r=(cash[s]-cash[s-5])*(gaps[s+1]==gaps[s-5])
                cov=.91*cov+r.T@r/len(s)
            sd=cov.diagonal().clip(.0001)**.5
            rho=torch.as_tensor((cov/np.outer(sd,sd)).clip(-.85,.85),device=device,dtype=torch.float32)
            sl=slice(a+t,min(a+t+40,b))
            tensor=torch.as_tensor(np.stack((xx[0][sl],xx[1][sl]),axis=2),device=device).float()
            v=torch.as_tensor(vol[sl],device=device)
            _,_,logits,means=net(tensor,v)
            prob=logits.softmax(-1)
            outputs=[]
            for h in (2,3):
                vals=means[:,:,:,h]*v[:,:,None,None]
                bid=components(prob[:,:,0,h],vals[:,:,0],rho)
                ask=components(prob[:,:,1,h].flip((-1,)),-vals[:,:,1].flip((-1,)),rho)
                freq,size,delta=[(u+w)*.5 for u,w in zip(bid,ask)]
                consensus=torch.sign(bid[0])*torch.minimum(abs(bid[0]),abs(ask[0]))*(bid[0]*ask[0]>0)
                # Frequency minus size isolates the two channels while conditioning on the incumbent below.
                outputs.append(torch.stack(((freq-size).mean(2),delta.mean(2),
                                            (consensus-freq).mean(2)),axis=-1))
            z=torch.stack(outputs,dim=-1).cpu().numpy().astype(float).reshape(len(v),50,D)
            curve=p[sl].astype(float)
            curve-=curve.mean(1,keepdims=True)
            ct=curve.transpose(0,2,1)
            z-=z.mean(1,keepdims=True)
            out[sl]=z-curve@np.linalg.solve(ct@curve+.001*np.eye(3),ct@z)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def weights(history,k):
    return stages.regularize(history,0,np.zeros((3,D)),np.arange(D).reshape(3,2))


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    quote.law.network.cache_clear()
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
