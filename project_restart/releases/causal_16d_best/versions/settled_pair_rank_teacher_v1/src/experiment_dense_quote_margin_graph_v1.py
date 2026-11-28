"""Reconcile side-specific pair margins into a simultaneous forecast for the 50 stocks."""
import sys

import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_quote_pair_payoff_law_v1 as parent

ref,tower,onset,rel,stages=parent.ref,parent.tower,parent.onset,parent.rel,parent.stages
TARGETS=(2,)
ARMS=('confidence_weighted_margins','precision_weighted_sides','conservative_margins')
D=6
OUT=ref.OUT.parent/'dense_quote_margin_graph_v1'
STAGES=(*ref.model.STAGES,'quote_margin_graph')


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    end=6 if day<8 else 8 if day<12 else 12 if day<16 else 16
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[end,p]


def gap(x):
    return x[:,:,None]-x[:,None,:]


def margin(prob,means,volume,h,current,curve):
    level=means[:,:,:,h]*volume[:,:,None,None]
    level[:,:,1]=-level[:,:,1]
    pr=prob[:,:,:,h]
    side=(level*pr).sum(-1)
    var=(pr*(level-side[...,None]).square()).sum(-1)
    b,a=gap(side[...,0]),gap(side[...,1])
    vb=var[...,0,None]+var[:,None,:,0]
    va=var[...,1,None]+var[:,None,:,1]
    uncertainty=(vb+va+.02).sqrt()
    original=gap(current)
    average=.5*(a+b)
    # Shape and precision of each edge vary across pairs, so the requested margins
    # need not sum to zero on a cycle. Solve jointly for stock adjustments.
    reliability=1./(1.+abs(b-a)/uncertainty+.6*abs(original)/uncertainty)
    precision=(b*(va+.02)+a*(vb+.02))/(va+vb+.04)
    shared=torch.sign(a)*torch.minimum(abs(a),abs(b))*(a*b>0)
    requested=torch.stack((average-original,precision-average,shared-average),axis=-1)
    rhs=(reliability[...,None]*requested).sum(2)
    lap=torch.diag_embed(reliability.sum(2)+12.)-reliability
    update=torch.linalg.solve(lap,rhs)
    # Measure contributions outside both the incumbent and the simple side average.
    basis=torch.cat((curve,side.mean(-1,keepdim=True)),axis=2)
    basis=basis-basis.mean(1,keepdim=True)
    tr=basis.transpose(1,2)
    gram=tr@basis+.002*torch.eye(4,device=current.device)
    return update-basis@torch.linalg.solve(gram,tr@update)


@torch.inference_mode()
def design(streams):
    raw,grid,end,p=streams
    law=parent.quote.law
    net=law.network(end)
    device=next(net.parameters()).device
    geo={k:getattr(net,k).cpu().numpy() for k in law.side.GEOM_KEYS}
    xx,vol,_,_=law.side.frames(raw,geo)
    out=np.zeros((*p.shape[:2],D))
    for start in range(0,len(p),40):
        sl=slice(start,start+40)
        v=torch.as_tensor(vol[sl],device=device)
        inputs=torch.as_tensor(np.stack((xx[0][sl],xx[1][sl]),axis=2),device=device).float()
        _,_,logits,means=net(inputs,v)
        prob=logits.softmax(-1)
        curve=torch.as_tensor(p[sl],device=device).float()
        full=margin(prob,means,v,2,curve[...,2],curve)
        late=margin(prob,means,v,3,curve[...,2]-law.side.RATIO*curve[...,1],curve)
        out[sl]=torch.stack((full,late),axis=-1).reshape(len(v),50,D).cpu().numpy()
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


weights=parent.weights


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    parent.quote.law.network.cache_clear()
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
