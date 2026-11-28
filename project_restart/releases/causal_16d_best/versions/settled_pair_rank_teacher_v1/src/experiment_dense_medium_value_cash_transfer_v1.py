"""Pass the verified twenty-tick value correction to the sixty-tick cash curve."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_short_news_cash_transfer_v1 as near
import prepare_dense_all_vintage_book_value_reference_v1 as ref

tower,rel,onset,stages = near.tower,near.rel,near.onset,near.stages
OUT = ref.OUT.parent/'dense_medium_value_cash_transfer_v1'
TARGETS = (2,)
ARMS = ('first_twenty_ticks','market_and_name_continuation','confirmed_future_installments')
STAGES = (*near.STAGES,'all_vintage_book_value','medium_value_cash_transfer')
D = 3


def stage_streams(day,kind):
    grid,old = stages.streams_with_grid(day,kind,(),ref.parent.OUT)
    p = stages.streams_with_grid(day,kind,(),ref.OUT)[-1]
    return [grid,old,p]


def next_installments(value):
    # Estimate two future disjoint twenty-tick corrections using observations already issued.
    x = np.stack((value,stages.moving(value,20),stages.moving(value,80)),axis=2)
    g = np.zeros((4,4))
    forecast = np.zeros_like(value)
    for start in range(100,len(x),60):
        t = np.arange(start-100,start-40,5)
        future = value[t+20]+value[t+40]
        rows = np.concatenate((x[t],future[...,None]),2).reshape(-1,4)
        g = .85*g+rows.T@rows
        penalty = 2*np.diag(g.diagonal()[:3].clip(1e-12))
        w = np.linalg.solve(g[:3,:3]+penalty,g[:3,3]).clip(-2,2)
        forecast[start:start+60] = x[start:start+60]@w
    return forecast


def design(streams):
    grid,old,p = streams
    code = tower.curve.codec()
    out = np.zeros((*p.shape[:2],D))
    for a,b in rel.fields.parent.sessions(grid):
        curve = tower.physical(p[a:b].astype(float),code)
        dx = curve[...,1]-tower.physical(old[a:b].astype(float),code)[...,1]
        mean = dx.mean(1,keepdims=True)
        local = dx-mean
        later = next_installments(mean)+next_installments(local)
        confirmed = near.base.peers.vintage.shared(dx,later)
        for j,amount in enumerate((dx,dx+later,dx+confirmed)):
            out[a:b,:,j] = np.exp(curve[...,2]*code[0]/code[6])*np.expm1(amount*code[0]/code[6])*code[6]/code[0]
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def weights(history,k):
    return stages.regularize(history,0,.5*np.eye(D),[np.array([j]) for j in range(D)])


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
