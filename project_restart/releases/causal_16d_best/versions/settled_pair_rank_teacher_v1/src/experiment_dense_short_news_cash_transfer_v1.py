"""Transfer a verified five-tick correction to longer targets via expected non-overlapping future slices."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_state_matched_morning_v1 as market
import prepare_dense_cross_feature_innovations_reference_v1 as ref

base,tower,rel,onset,stages = market.base,market.tower,market.rel,market.onset,market.stages
TARGETS = (1,2)
ARMS = ('current_cash_slice','predicted_future_slices','confirmed_continuation')
OUT = ref.OUT.parent/'dense_short_news_cash_transfer_v1'
STAGES = ('paired_session_meta_router','cross_feature_innovations','short_news_transfer')
D = 6


def stage_streams(day,kind):
    grid,old = stages.streams_with_grid(day,kind,(),ref.parent.OUT)
    parent = stages.streams_with_grid(day,kind,(),ref.OUT)[-1]
    p = parent
    if kind=='rolling' and 8<=day<16:
        old,p = old.copy(),p.copy()
        offset = tower.src.prior.base.ref.short_market_changes()[day][:,None]
        old[...,0] += offset
        p[...,0] += offset
    return [grid,old,p,parent]


def future_estimate(series,h):
    n = len(series)
    filt = np.stack((series,stages.moving(series,5),stages.moving(series,25)),axis=2)
    history = np.zeros((4,4))
    out = np.zeros_like(series)
    for i in range(h+80,n,80):
        # All future corrections in the regression response were already issued before i.
        old = np.arange(i-h-80,i-h,5)
        future = sum(series[old+lag] for lag in range(5,h,5))
        row = np.concatenate((filt[old],future[...,None]),axis=2).reshape(-1,4)
        history = .9*history+row.T@row
        cov = history[:3,:3]
        penalty = np.diag(cov.diagonal().clip(1e-10))
        w = np.linalg.solve(cov+2*penalty,history[:3,3]).clip(-3,3)
        out[i:i+80] = filt[i:i+80]@w
    return out


def design(streams):
    grid,old,p,parent = streams
    code = tower.curve.codec()
    out = np.zeros((*p.shape[:2],2,3))
    for a,b in rel.fields.parent.sessions(grid):
        current = tower.physical(p[a:b].astype(float),code)
        dx = current[...,0]-tower.physical(old[a:b].astype(float),code)[...,0]
        avg = dx.mean(1,keepdims=True)
        for j,h in enumerate((20,60)):
            future = future_estimate(dx-avg,h)+future_estimate(avg,h)
            confirm = base.peers.vintage.shared(dx,future)
            for arm,amount in enumerate((dx,dx+future,dx+confirm)):
                # Transform the cash increment back at the incumbent's longer-horizon forecast.
                out[a:b,:,j,arm] = (np.exp(current[...,j+1]*code[0]/code[6])*
                    np.expm1(amount*code[0]/code[6])*code[5+j]/code[0])
    return out.reshape(*p.shape[:2],D)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def weights(history,k):
    return .5*np.eye(D)[(k-1)*3:k*3]


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    p[...,1:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
