"""Forecast the next two 20-tick quotes from the opposite panel's current forecast distribution."""
from functools import lru_cache
import sys

import numpy as np
import torch

from audit_dense_horizon_leg_noise_v1 import physical, curve
import experiment_dense_survival_weighted_market_v1 as src

ref, REFERENCE, read_p = src.ref, src.REFERENCE, src.read_p
rel, strip = src.rel, src.strip
OUT = REFERENCE.parent/'dense_cross_panel_tower_readout_v1'
ARMS = ('future_quote_tower', 'realized_forward_cash', 'cash_quote_agreement')
TARGETS = (2,)
# Mean issued quotes, then spread, skew and rank-conditional quotes from each panel.
D = 18


def panel_state(q):
    mean = q.mean(1)
    relative = q-mean[:, None, :]
    curvature = relative[:, :, 2]-relative[:, :, 1]
    # Quantile selection uses only the 25 current donor forecasts.
    def trimmed_curves(score):
        direction = np.argsort(score, axis=1, kind='stable')
        sorted_rows = np.take_along_axis(relative, direction[:, :, None], axis=1)
        return sorted_rows[:, :6].mean(1)+sorted_rows[:, -6:].mean(1)
    sd = np.sqrt(np.mean(relative**2, axis=1)).clip(1e-5)
    signed_spread = sd*np.tanh(mean/(sd+.03))
    skew = np.mean(relative*np.abs(relative), axis=1)/sd
    return np.column_stack((mean, signed_spread, skew, trimmed_curves(curvature),
                            trimmed_curves(relative[:, :, 0]), trimmed_curves(relative[:, :, 1])))


def session(p, code, groups):
    q = physical(p.astype(float), code)
    return q, np.stack([panel_state(q[:, ids]) for ids in groups], axis=1)


@lru_cache(maxsize=12)
def record(day):
    raw, grid = [src.onset.settled.load(day, k) for k in ('x','time')]
    p = read_p(day)
    code = curve.codec()
    groups = src.prior.base.split()
    grams = []
    for a, b, m, ok in src.event.sessions(raw, grid):
        q, x = session(p[a:b], code, groups)
        path = m.cumsum(0)
        gaps = np.vstack((np.zeros(50), (~ok).cumsum(0)))
        t = np.arange(15+day%5, b-a-60, 5)
        for k, receiver in enumerate(groups[::-1]):
            valid = (gaps[t+61][:, receiver]==gaps[t][:, receiver])
            enough = valid.sum(1)>=18
            denom = valid.sum(1).clip(1)
            def avg(v):
                return (v[:, receiver]*valid).sum(1)/denom
            implied = avg(q[t, :, 2]-q[t, :, 1])
            forecast = avg(q[t+20, :, 1]+q[t+40, :, 1])
            payout = avg(path[t+60]-path[t+20])
            mat = np.column_stack((x[t,k], forecast-implied, payout-implied))[enough]
            # Remove day and session level differences before fitting the conditional curves.
            mat -= mat.mean(0)
            grams.append(mat.T@mat/len(mat))
    return np.mean(grams, axis=0)


def train(end):
    g = np.stack([record(d) for d in range(4, end)])
    mean = g.mean(0)
    proj = np.eye(D)[:,3:]
    control = mean[:3,:3]
    proj[:3] = -np.linalg.solve(control+.015*np.diag(control.diagonal().clip(1e-8)),
                                mean[:3,3:D])
    cov = proj.T@mean[:D,:D]@proj
    sd = cov.diagonal().clip(1e-7)**.5
    eig, v = np.linalg.eigh(cov/np.outer(sd,sd))
    basis = proj@(v/(sd[:,None]*np.sqrt(eig.clip(0)+.75)))
    rhs = basis.T@g[:,:D,D:]
    mean_rhs = rhs.mean(0)
    stable = mean_rhs**3/(mean_rhs**2+rhs.var(0)/len(g)+1e-9)
    teacher, truth = stable.T
    agreement = np.where(teacher*truth>0, np.sign(truth)*np.minimum(abs(teacher),abs(truth)), 0.)
    weights = np.stack((teacher, truth, agreement))@basis.T
    return np.r_[curve.codec(),src.prior.base.split().ravel(),weights.ravel()]


def signals(raw,grid,p,bank):
    code = bank[:7]
    groups = bank[7:57].astype(int).reshape(2,25)
    weights = bank[57:].reshape(len(ARMS),D)
    out = np.empty((*p.shape[:2],len(ARMS),1))
    for a,b in rel.fields.parent.sessions(grid):
        _, states = session(p[a:b], code, groups)
        for k, receiver in enumerate(groups[::-1]):
            out[a:b, :, :, 0][:, receiver] = (states[:,k]@weights.T)[:,None]
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__ == '__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
