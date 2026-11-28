"""Test whether the stock-relative part of the twenty-tick correction carries into the long maturity."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_medium_value_cash_transfer_v1 as prior

ref,tower,rel,onset,stages = prior.ref,prior.tower,prior.rel,prior.onset,prior.stages
OUT = ref.OUT.parent/'dense_relative_medium_cash_transfer_v1'
TARGETS = (2,)
ARMS = ('stock_relative_slice','market_slice','outside_incumbent_curve')
STAGES = (*prior.STAGES[:-1],'relative_medium_value_cash_transfer')
D = 3
stage_streams = prior.stage_streams
weights = prior.weights


def design(streams):
    grid,old,p = streams
    code = tower.curve.codec()
    result = np.empty((*p.shape[:2],D))
    for a,b in rel.fields.parent.sessions(grid):
        q = tower.physical(p[a:b].astype(float),code)
        previous = tower.physical(old[a:b].astype(float),code)
        delta = q[...,1]-previous[...,1]
        mean = delta.mean(1,keepdims=True)
        local = delta-mean
        # Keep the part outside the old three-horizon cross-sectional forecast, including Y2 before its update.
        directions = previous-previous.mean(1,keepdims=True)
        tr = directions.transpose(0,2,1)
        gram = tr@directions
        penalty = .10*np.eye(3)*np.diagonal(gram,axis1=1,axis2=2)[:,None,:]+1e-9*np.eye(3)
        co = np.linalg.solve(gram+penalty,tr@local[...,None])
        unique = local-(directions@co)[...,0]
        for j,amount in enumerate((local,mean,unique)):
            native = np.exp(q[...,2]*code[0]/code[6])*np.expm1(amount*code[0]/code[6])*code[6]/code[0]
            result[a:b,:,j] = native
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
