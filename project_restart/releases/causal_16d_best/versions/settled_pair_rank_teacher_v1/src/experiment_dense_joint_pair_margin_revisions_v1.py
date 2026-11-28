"""Combine two separately replayed pair corrections, measuring their overlap on expanding-window forecasts."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_quote_margin_graph_reference_v1 as ref
import prepare_dense_pairwise_stage_crossings_reference_v1 as crossing

tower,onset,rel,stages=ref.model.tower,ref.model.onset,ref.model.rel,ref.model.stages
TARGETS=(2,)
ARMS=('add_crossing_revision','outside_quote_revision','shared_and_specific')
D=4
OUT=ref.OUT.parent/'dense_joint_pair_margin_revisions_v1'
STAGES=(*ref.model.STAGES,crossing.model.STAGES[-1],'joint_pair_margin_revisions')


def stage_streams(day,kind):
    return stages.streams_with_grid(day,kind,('shared_stock_field_subspace','pairwise_stage_crossings'),ref.OUT)


def design(streams):
    _,base,cross,p=streams
    move=cross[...,2].astype(float)-base[...,2]
    graph=p[...,2].astype(float)-base[...,2]
    shared=graph*((move*graph).sum(1,keepdims=True)/((graph**2).sum(1,keepdims=True)+.00002))
    free=move-shared
    return np.stack((move,free,shared,free),axis=2)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def weights(history,k):
    # Each branch is independently calibrated; preserve the unit forecast as an
    # explicit candidate and estimate any overlap adjustment solely from earlier dates.
    initial=np.array([[1.,0.,0.,0.],[0.,1.,0.,0.],[0.,0.,1.,1.]])
    active=[m for m in history if m[0,3,3]/m[0,0,0]>1e-12]
    if not active:
        return initial
    g=np.stack([m[0,1:,1:]/m[0,0,0]-np.outer(m[0,0,1:],m[0,0,1:])/m[0,0,0]**2 for m in active])
    c=g[:,2:,2:]
    grad=g[:,2:,1]/(g[:,0,1]/g[:,0,0])[:,None]-g[:,2:,0]
    w=initial.copy()
    for arm,ids in ((1,[1]),(2,[2,3])):
        err=(grad-c@initial[arm])[:,ids]
        mu=err.mean(0)
        mu=mu**3/(mu*mu+3*err.var(0)/len(err)+1e-15)
        mat=c.mean(0)[np.ix_(ids,ids)]
        step=np.linalg.solve(mat+6*np.diag(mat.diagonal().clip(1e-9)),mu)
        w[arm,ids]+=step.clip(-.5,.5)
    return w


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
