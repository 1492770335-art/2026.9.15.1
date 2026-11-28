"""Find portfolios whose response to a market-wide book move repeats on distinct training dates."""
from functools import lru_cache
import sys

import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_book_noise_control_v1 as base
from experiment_dense_stage_revision_dynamics_v1 import moving

ref, tower, rel, onset, strip = base.ref, base.tower, base.rel, base.onset, base.strip
read_p, REFERENCE = base.read_p, base.REFERENCE
OUT = REFERENCE.parent / 'dense_replicated_book_portfolios_v1'
ARMS = ('replicated_market', 'replicated_stock_portfolios', 'joint_market_and_portfolios')
TARGETS = (1, 2)


@lru_cache(maxsize=1)
def scaler():
    with np.load(base.upstream.OUT / 'weights.npz') as saved:
        return saved['enc_center'], saved['enc_scale']


def features(raw, grid, prediction, scaler_values=None):
    center, scale = scaler() if scaler_values is None else scaler_values
    for a, b in rel.fields.parent.sessions(grid):
        stock_books = []
        sorted_books = []
        for lo in range(a, b, 128):
            t = np.arange(lo, min(lo+128, b))
            book = base.upstream.features.state(raw[t], center, scale)
            old = prediction[np.maximum(t-20, a), :, 2].astype(float)
            rank = np.tanh((old-old.mean(1, keepdims=True))/(old.std(1, keepdims=True)+.03))
            rank -= rank.mean(1, keepdims=True)
            stock_books.append(book.mean(1, dtype=float))
            sorted_books.append((book*rank[..., None]).mean(1))
        book, spread = np.concatenate(stock_books), np.concatenate(sorted_books)
        fast = moving(book, 20)
        q = prediction[a:b].mean(1, dtype=float)
        yield a, b, np.column_stack((q-moving(q, 120), book-fast,
                                     fast-moving(book, 120), spread-moving(spread, 60)))


@lru_cache(maxsize=12)
def record(day, targets=TARGETS):
    raw, grid, y = [onset.settled.load(day,k) for k in ('x','time','y')]
    pred = read_p(day)
    grams, payoffs = [], []
    for a, b, x in features(raw, grid, pred):
        t = np.arange(a+day%7, b, 7)
        if len(t)<2:
            continue
        x = x[t-a]
        x = x-x.mean(0)
        error = np.empty((len(t), 50, len(targets)))
        for i, target in enumerate(targets):
            q = pred[t, :, target].astype(float)
            ytrue = y[t, :, target].astype(float)
            slope = np.mean((q-q.mean())*(ytrue-ytrue.mean()))/max(q.var(), 1e-9)
            error[..., i] = ytrue/np.clip(slope,.25,3)-q
        grams.append(x.T@x/len(x))
        payoffs.append((x.T@error.reshape(len(x),-1)/len(x)).reshape(x.shape[1],50,len(targets)))
    return np.mean(grams, axis=0), np.mean(payoffs, axis=0)


def fit(cov, pay):
    n = len(cov)
    proj = np.eye(n)[:, 3:]
    proj[:3] = -base.solve(cov[:3,:3], cov[:3,3:], .10)
    residual = proj.T@cov@proj
    sd = residual.diagonal().clip(1e-9)**.5
    val, vec = np.linalg.eigh(residual/np.outer(sd,sd))
    basis = proj@(vec/(sd[:,None]*np.sqrt(val.clip(0)+3)))
    out = np.zeros((n,50,3))
    responses = basis.T@pay
    market = responses.mean(2)
    for col, daily in enumerate((market[...,None], responses-market[...,None])):
        # Cross-date products remove the self-product of each noisy daily estimate.
        # Negative eigenvalues mean that the direction did not replicate.
        total = daily.sum(0)
        repeat = (total.T@total-np.einsum('dfi,dfj->ij',daily,daily))/(len(daily)*(len(daily)-1))
        values, portfolios = np.linalg.eigh(repeat)
        portfolios = portfolios[:, -4:]
        values = np.maximum(values[-4:], 0)
        energy = np.square(daily@portfolios).sum(1).mean(0)
        shrink = values/energy.clip(1e-12)
        co = basis@daily.mean(0)@(portfolios*shrink)@portfolios.T
        out[...,col] = co
    out[...,2] = out[...,0]+out[...,1]
    return out


def train(end):
    grams, pay = zip(*(record(d) for d in range(4,end)))
    return np.stack([fit(np.mean(grams,axis=0), np.asarray(pay)[...,k]) for k in range(len(TARGETS))])


def signals(raw, grid, p, bank):
    out = np.empty((*p.shape[:2],len(ARMS),len(TARGETS)))
    for a,b,x in features(raw,grid,p):
        for i, co in enumerate(bank):
            out[a:b,:,:,i] = (x@co.reshape(len(co),-1)).reshape(-1,50,len(ARMS))
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
