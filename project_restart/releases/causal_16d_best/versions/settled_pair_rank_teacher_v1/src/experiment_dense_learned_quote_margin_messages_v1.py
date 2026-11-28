"""Train symmetric pair weights and antisymmetric messages to improve coherent stock-level return predictions."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from functools import lru_cache
import json
import sys
import numpy as np
import torch
from torch import nn
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_supervised_pair_margin_prices_v1 as data
import prepare_dense_joint_pair_margin_revisions_reference_v1 as ref

tower,onset,rel,stages=data.tower,data.onset,data.rel,data.stages
TARGETS=(1,2)
ARMS=('trained_graph','learned_edge_increment','maturity_combination')
D=3
OUT=ref.OUT.parent/'dense_learned_quote_margin_messages_v1'
STAGES=(*ref.model.STAGES,'learned_quote_margin_messages')
stage_streams=data.stage_streams
RATIO=float(data.graph.parent.quote.law.side.RATIO)


def pair(x):
    return x[:,:,None]-x[:,None,:]


class MessageNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.gate=nn.Sequential(nn.Linear(7,12),nn.Tanh(),nn.Linear(12,3))
        nn.init.zeros_(self.gate[-1].weight)
        nn.init.zeros_(self.gate[-1].bias)

    def forward(self,law,p,edge_prior=None):
        # All learned edge inputs are invariant under interchanging two stocks.
        # The margin and its revision change sign under that interchange.
        curve=torch.stack((p[...,1],p[...,2],p[...,2]-RATIO*p[...,1]),axis=-1)
        vals=law[:,:,:,1:,0]
        variance=law[:,:,:,1:,1].clamp_min(.0001)
        bid,ask=pair(vals[:,:,0]),pair(vals[:,:,1])
        vb=variance[:,:,None,0]+variance[:,None,:,0]
        va=variance[:,:,None,1]+variance[:,None,:,1]
        unit=(vb+va+.02).sqrt()
        base=pair(curve)
        delta=.5*(bid+ask)-base
        diff=bid-ask
        current=abs(base)/unit
        spread=abs(diff)/unit
        seasonal=unit/(.15+unit.mean((1,2),keepdim=True))
        agree=(bid-base)*(ask-base)/(unit*unit)
        prev=delta[...,1:2]/unit[...,1:2]
        horizon=torch.tensor([-.8,1.,.3],device=p.device).expand_as(delta)
        x=torch.stack((current.tanh(),spread.tanh(),(delta.abs()/unit).tanh(),agree.tanh(),
                       (seasonal-1).tanh(),(prev*delta/unit).tanh(),horizon),axis=-1)
        confidence=1./(1+spread+.6*current)
        if edge_prior is not None:
            confidence=confidence*edge_prior
        g=self.gate(x).tanh()
        w=confidence*(1+.75*g[...,0])
        desired=(1+g[...,1])*delta+.5*g[...,2]*diff*(va-vb)/(va+vb+.02)
        def solve(weight,margin):
            matrix=weight.permute(0,3,1,2)
            denom=matrix.sum(-1)+12.
            rhs=(weight*margin).sum(2).transpose(1,2)
            value=rhs/denom
            for _ in range(2):
                value=(rhs+(matrix@value[...,None])[...,0])/denom
            return value.transpose(1,2)
        trained=solve(w,desired)
        anchor=solve(confidence,delta)
        # Remove the ordinary per-stock expert blend before measuring new directions.
        basis=torch.cat((p,vals.mean(2)),axis=2)
        basis=basis-basis.mean(1,keepdim=True)
        tr=basis.transpose(1,2)
        gram=tr@basis+.01*torch.eye(6,device=p.device)
        z=torch.cat((trained,trained-anchor),axis=2)
        z=z-z.mean(1,keepdim=True)
        z=z-basis@torch.linalg.solve(gram,tr@z)
        return z[...,:3],z[...,3:]


@lru_cache(maxsize=12)
def samples(day):
    _,law,p=stage_streams(day,'rolling')
    t=np.arange(day%11,len(p),11)
    y=onset.settled.load(day,'y')[t].astype(np.float32)
    pred=p[t].copy()
    cp=pred-pred.mean(1,keepdims=True)
    cy=y-y.mean(1,keepdims=True)
    beta=((cy*cp).sum((0,1))/(cp**2).sum((0,1)).clip(.001)).clip(.3,3)
    err=cy/beta-cp
    y=np.stack((err[...,1],err[...,2],err[...,2]-RATIO*err[...,1]),axis=2)
    return law[t],pred,y


def device():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def fit(end):
    dev=device()
    torch.manual_seed(31793)
    x,p,y=[torch.as_tensor(np.concatenate(z),device=dev).float() for z in zip(*(samples(d) for d in range(4,end)))]
    net=MessageNet().to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.06)
    # Bound the influence of a single realized jump on the graph's shared gates.
    label=y.clamp(-3,3)
    for _ in range(3):
        for ids in torch.randperm(len(x),device=dev).split(20):
            pred,_=net(x[ids],p[ids])
            loss=(pred.square()-2*pred*label[ids]).mean()+.00005*net.gate[-1].weight.square().mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
    torch.save(net.cpu().state_dict(),OUT/f'net_{end}.pt')
    print('fitted',end,flush=True)


@torch.inference_mode()
def design(streams):
    end,law,p=streams
    dev=device()
    net=MessageNet().to(dev).eval()
    net.load_state_dict(torch.load(OUT/f'net_{end}.pt',map_location='cpu',weights_only=True))
    out=np.zeros((*p.shape[:2],D,2))
    for start in range(0,len(p),24):
        sl=slice(start,start+24)
        v,u=net(torch.as_tensor(law[sl],device=dev),torch.as_tensor(p[sl],device=dev))
        joint=.5*(v[...,1]+RATIO*v[...,0]+v[...,2])
        for j,total in enumerate(((joint-v[...,2])/RATIO,joint)):
            z=torch.stack((v[...,j],u[...,j],total-v[...,j]),axis=2)
            out[sl,:,:,j]=z.cpu().numpy()
    return out


def moments(day):
    streams=stage_streams(day,'rolling')
    x=design(streams)
    p=streams[-1]
    y=onset.settled.load(day,'y')
    gs=[]
    for j,k in enumerate(TARGETS):
        rows=np.column_stack((np.ones(y.shape[0]*50),p[...,k].ravel(),y[...,k].ravel(),x[...,j].reshape(-1,D)))
        gs.append(rows.T@rows)
    return np.stack(gs)


def weights(history,k):
    return stages.regularize(history,TARGETS.index(k),np.zeros((3,D)),[[i] for i in range(D)])


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    samples.cache_clear()
    data.rolling_law.cache_clear()
    data.graph.parent.quote.law.network.cache_clear()
    for end in (6,8,12):
        fit(end)
    stages.early.run_rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        fit(16)


def predict(streams,w):
    p=streams[-1].copy()
    x=design(streams)
    for j,k in enumerate(TARGETS):
        if np.any(w[:,j]):
            p[...,k]+=(x[...,j]@w[:,j]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
