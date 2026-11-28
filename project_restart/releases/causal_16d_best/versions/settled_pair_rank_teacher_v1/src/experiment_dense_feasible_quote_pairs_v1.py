"""Reweight conditional bid/ask outcome pairs according to the minimum feasible future spread."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_signal_confirmation_scale_v1 as base
import experiment_dense_side_law_repricing_v1 as law

ref,tower,onset,rel,stages=base.ref,base.tower,base.onset,base.rel,base.stages
TARGETS=(0,1,2)
ARMS=('independent_quotes','volatility_weighted_projection','replicated_coupling')
D=6
OUT=ref.OUT.parent/'dense_feasible_quote_pairs_v1'
STAGES=(*ref.model.STAGES,'feasible_quote_pairs')


def stage_streams(day,kind):
    raw,grid,p=base.stage_streams(day,kind)
    end=6 if day<8 else 8 if day<12 else 12 if day<16 else 16
    return raw,grid,end,p


def pair_changes(prob,mean,vol,spread,quantum):
    # Side labels are oriented toward the mid. Their sum is minus twice the spread change in return units.
    bid,ask=[mean[:,:,j,:3,:]*vol[:,:,None,None] for j in (0,1)]
    pb,pa=[prob[:,:,j,:3,:] for j in (0,1)]
    mid=(bid[...,None]-ask[...,None,:])*.5
    tick=quantum[:,:,None]*law.side.phase.inn.SCALE
    room=2*(spread[:,:,None]-1).clip(0)*tick
    violation=(bid[...,None]+ask[...,None,:]-room[...,None,None]).clip(0)
    independent=pb[...,None]*pa[...,None,:]
    ends=pb.cumsum(-1)[...,None]
    starts=(pb.cumsum(-1)-pb)[...,None]
    # Opposite quantiles in the two oriented heads represent parallel movement in executable quotes.
    right=(1-pa.cumsum(-1)+pa)[...,None,:]
    left=(1-pa.cumsum(-1))[...,None,:]
    paired=(np.minimum(ends,right)-np.maximum(starts,left)).clip(0)
    penalty=np.exp(-np.minimum((violation/(tick[...,None,None]+.03))**2,16))
    def revised(w):
        keep=w*penalty
        keep/=keep.sum((-1,-2),keepdims=True).clip(1e-15)
        return ((keep-w)*mid).sum((-1,-2))
    first=revised(independent)
    other=revised(.15*independent+.85*paired)
    agree=np.sign(first)*np.minimum(abs(first),abs(other))*(first*other>0)
    vb=(pb*(bid-(pb*bid).sum(-1,keepdims=True))**2).sum(-1)
    va=(pa*(ask-(pa*ask).sum(-1,keepdims=True))**2).sum(-1)
    # Shift the less certain side further when enforcing the minimum-width bound.
    projection=.5*(va-vb)/(va+vb+.01)*(independent*violation).sum((-1,-2))
    return np.stack((first,projection,agree),axis=2)


@torch.inference_mode()
def design(streams):
    raw,grid,end,p=streams
    net=law.network(end)
    geometry={k:getattr(net,k).cpu().numpy() for k in law.side.GEOM_KEYS}
    xx,v,sp,quantum=law.side.frames(raw,geometry)
    out=np.empty((*p.shape[:2],D,3))
    for t in range(0,len(p),40):
        sl=slice(t,t+40)
        x=np.stack((xx[0][sl],xx[1][sl]),axis=2)
        _,_,logits,means=net(torch.from_numpy(x).cuda().float(),torch.from_numpy(v[sl]).cuda())
        adj=pair_changes(logits.softmax(-1).cpu().numpy().astype(float),means.cpu().numpy().astype(float),
                         v[sl],sp[sl],quantum[sl])
        common=adj.mean(1,keepdims=True)
        out[sl,:,0::2,:]=adj-common
        out[sl,:,1::2,:]=common
    return out


def moments(day):
    streams=stage_streams(day,'rolling')
    x=design(streams)
    p=streams[-1].copy()
    if 8<=day<16:
        p[...,0]+=tower.src.prior.base.ref.short_market_changes()[day][:,None]
    y=onset.settled.load(day,'y')
    rows=[]
    for k in TARGETS:
        v=np.column_stack((np.ones(len(y)*50),p[...,k].ravel(),y[...,k].ravel(),x[...,k].reshape(-1,D)))
        rows.append(v.T@v)
    return np.stack(rows)


def weights(history,k):
    return stages.regularize(history,k,np.zeros((3,D)),np.arange(D).reshape(3,2))


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    law.network.cache_clear()
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    x=design(streams)
    for k in TARGETS:
        if np.any(w[:,k]):
            p[...,k]+=(x[...,k]@w[:,k]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
