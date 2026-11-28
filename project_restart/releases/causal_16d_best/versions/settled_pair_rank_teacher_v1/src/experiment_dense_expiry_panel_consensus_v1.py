"""Price a common future interval with disjoint groups of recent and older issue times."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_paid_expiry_stage_news_v1 as paid

prior,ref,tower,rel,onset,stages = paid.prior,paid.ref,paid.tower,paid.rel,paid.onset,paid.stages
TARGETS = (2,)
ARMS = ('robust_early_interval','older_issue_consensus','robust_late_interval')
OUT = ref.OUT.parent/'dense_expiry_panel_consensus_v1'
STAGES = (*prior.STAGES,'expiry_panel_consensus')
D = 12
weights = prior.weights


def stage_streams(day,kind):
    return stages.streams_with_grid(day,kind,prior.prior.SOURCES,ref.OUT)


def shared(x,y):
    return np.where(x*y>0,np.sign(x)*np.minimum(abs(x),abs(y)),0.)


def outstanding(delta,start,end):
    estimates = []
    t = np.arange(len(delta))
    for age in range(0,61-end,5):
        pred = delta[(t-age).clip(0)]@prior.interval(age+start,age+end)
        pred[t<age] = 0.
        estimates.append(pred)
    mid = (len(estimates)+1)//2
    young = np.median(estimates[:mid],axis=0)
    old = np.median(estimates[mid:],axis=0)
    steady = shared(young,old)
    return shared(estimates[0],steady),steady


def design(streams):
    grid,*sources,p = streams
    code = tower.curve.codec()
    out = np.empty((*p.shape[:2],D))
    for a,b in rel.fields.parent.sessions(grid):
        q = tower.physical(p[a:b].astype(float),code)
        for j,(old,new) in enumerate(zip(sources,sources[1:])):
            dx = tower.physical(new[a:b].astype(float),code)-tower.physical(old[a:b].astype(float),code)
            dx -= dx.mean(1,keepdims=True)
            early,old_agree = outstanding(dx,0,20)
            late,_ = outstanding(dx,20,40)
            end = dx[...,2]
            for k,x in enumerate((early,old_agree,late)):
                amount = x-end*(x*end).sum(1,keepdims=True)/((end**2).sum(1,keepdims=True)+1e-8)
                out[a:b,:,3*j+k] = np.exp(q[...,2]*code[0]/code[6])*np.expm1(amount*code[0]/code[6])*code[6]/code[0]
    return out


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
