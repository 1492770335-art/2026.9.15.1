"""Transfer only the new or the persistent component of the medium-horizon stock portfolio."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_relative_medium_cash_transfer_v1 as prior

ref,tower,rel,onset,stages = prior.ref,prior.tower,prior.rel,prior.onset,prior.stages
OUT = ref.OUT.parent/'dense_medium_cash_innovation_v1'
TARGETS = (2,)
ARMS = ('new_portfolio_direction','recurring_portfolio_direction','confirmed_by_two_lookbacks')
STAGES = (*prior.STAGES[:-1],'medium_cash_innovation')
D = 3
stage_streams,weights = prior.stage_streams,prior.weights


def design(streams):
    grid,old,p = streams
    code = tower.curve.codec()
    result = np.empty((*p.shape[:2],D))
    for a,b in rel.fields.parent.sessions(grid):
        q = tower.physical(p[a:b].astype(float),code)
        previous = tower.physical(old[a:b].astype(float),code)
        delta = q[...,1]-previous[...,1]
        delta -= delta.mean(1,keepdims=True)
        t = np.arange(len(delta))
        history = []
        for ages in ((5,10),(20,40)):
            earlier = np.stack([delta[(t-h).clip(0)]*(t>=h)[:,None] for h in ages],axis=2)
            tr = earlier.transpose(0,2,1)
            gram = tr@earlier
            regularizer = .25*np.eye(2)*np.diagonal(gram,axis1=1,axis2=2)[:,None,:]+1e-10*np.eye(2)
            co = np.linalg.solve(gram+regularizer,tr@delta[...,None])
            history.append((earlier@co)[...,0])
        repeat = .5*(history[0]+history[1])
        strong = prior.prior.near.base.peers.vintage.shared(*history)
        for j,amount in enumerate((delta-repeat,repeat,strong)):
            result[a:b,:,j] = np.exp(q[...,2]*code[0]/code[6])*np.expm1(amount*code[0]/code[6])*code[6]/code[0]
    return result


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
