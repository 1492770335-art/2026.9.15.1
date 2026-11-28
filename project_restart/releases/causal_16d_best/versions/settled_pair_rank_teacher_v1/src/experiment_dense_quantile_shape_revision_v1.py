"""Separate stage revisions into stock reordering and changes to the cross-sectional forecast distribution."""
import sys

import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_shared_stock_field_subspace_reference_v1 as ref

tower,onset,rel,stages=ref.model.tower,ref.model.onset,ref.model.rel,ref.model.stages
TARGETS=(1,2)
ARMS=('stock_reordering','distribution_shape','reordering_and_shape')
SOURCES=('settled','basket_release','all_vintage_book_value','maturity_transfer_of_live_prices','joint_rank_transition')
D=2*(len(SOURCES)-1)
OUT=ref.OUT.parent/'dense_quantile_shape_revision_v1'
STAGES=(*ref.model.STAGES,'quantile_shape_revision')


def stage_streams(day,kind):
    return stages.streams_with_grid(day,kind,SOURCES,ref.OUT)


def coordinates(x):
    order=np.argsort(x,axis=1,kind='stable')
    ranks=np.argsort(order,axis=1,kind='stable')
    return np.take_along_axis(x,order,axis=1),ranks


def components(x,y):
    left,ra=coordinates(x)
    right,rb=coordinates(y)
    # Average the decomposition over moving ranks first and quantiles first.
    a=np.take_along_axis(left,rb,axis=1)
    b=np.take_along_axis(right,ra,axis=1)
    reorder=.5*((a-x)+(y-b))
    shape=(y-x)-reorder
    return reorder,shape-shape.mean(1,keepdims=True)


def design(streams,k):
    grid,*ps,p=streams
    cols=[]
    for first,second in zip(ps,ps[1:]):
        cols.extend(components(first[...,k].astype(float),second[...,k].astype(float)))
    return np.stack(cols,axis=2)


def moments(day):
    streams=stage_streams(day,'rolling')
    y=onset.settled.load(day,'y')
    rows=[]
    for k in TARGETS:
        x=design(streams,k)
        z=np.column_stack((np.ones(y.shape[0]*50),streams[-1][...,k].ravel(),
                           y[...,k].ravel(),x.reshape(-1,D)))
        rows.append(z.T@z)
    return np.stack(rows)


def weights(history,k):
    groups=(np.arange(0,D,2),np.arange(1,D,2),np.arange(D))
    prior=np.zeros((3,D))
    for j,idx in enumerate(groups):
        prior[j,idx]=.18
    return stages.regularize(history,TARGETS.index(k),prior,groups)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    for j,k in enumerate(TARGETS):
        if np.any(w[:,j]):
            p[...,k]+=(design(streams,k)@w[:,j]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
