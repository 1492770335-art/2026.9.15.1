"""Replace the capped maturity-transfer coefficient by a cross-day payoff and risk estimate."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_medium_book_impulse_response_v1 as impulse

prior,ref = impulse.prior,impulse.ref
tower,rel,onset,stages = prior.tower,prior.rel,prior.onset,prior.stages
TARGETS = (2,)
ARMS = ('pooled_payoff','leave_day_out_payoff','new_and_persistent_payoffs')
D = 3
OUT = ref.OUT.parent/'dense_medium_cash_calibration_v1'
STAGES = (*prior.STAGES,'risk_calibrated_medium_cash')


def stage_streams(day,kind):
    grid,old,medium = prior.stage_streams(day,kind)
    p = stages.streams_with_grid(day,kind,(),ref.OUT)[-1]
    return [grid,old,medium,p]


def design(streams):
    grid,old,medium,p = streams
    values = prior.design((grid,old,medium))
    return np.stack((values[:,:,1],values[:,:,0],p[:,:,2].astype(float)-medium[:,:,2]),axis=2)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def fit(grams,ids):
    covariance = grams.mean(0)
    risk = covariance[2:,2:][np.ix_(ids,ids)]
    initial = np.array([1.,0.])[ids]
    slope = covariance[0,1]/covariance[0,0]
    payment = covariance[2:,1][ids]/slope-covariance[2:,0][ids]
    regularized = risk+np.diag(risk.diagonal().clip(1e-12))
    w = initial+np.linalg.solve(regularized,payment-risk@initial)
    # Bound the change in cross-sectional forecast variance using only the fit dates.
    budget = .08*np.sqrt(covariance[0,0]/max(w@risk@w,1e-14))
    return w*min(1.,budget)


def weights(history,k):
    w = np.array([[1.,0.,-1.],[1.,0.,-1.],[1.,0.,-1.]])
    rows = []
    for record in history:
        g = record[0]
        # Reconstruct moments against the old Y3 forecast, before the transfer being replaced.
        transform = np.eye(6)[:,:5]
        transform[5,1] = -1.
        m = transform.T@g@transform/g[0,0]
        cov = m[1:,1:]-np.outer(m[0,1:],m[0,1:])
        if cov[2,2]>1e-12:
            rows.append(cov)
    if len(rows)<2:
        return w
    grams = np.stack(rows)
    one = np.array([0])
    w[0,0] = fit(grams,one)[0]
    omitted = [fit(np.delete(grams,j,axis=0),one)[0] for j in range(len(grams))]
    w[1,0] = min(omitted) if min(omitted)>0 else 0.
    w[2,:2] = fit(grams,np.arange(2))
    return w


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
