"""Predict future feature changes explicitly, with copying as the zero-change baseline."""
import sys
from functools import lru_cache
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_time_lagged_book_coordinates_v1 as features

ref,tower,rel,onset,strip = features.ref,features.tower,features.rel,features.onset,features.strip
REFERENCE,read_p,TARGETS = features.REFERENCE,features.read_p,features.TARGETS
OUT = REFERENCE.parent/'dense_predictable_book_changes_v1'
ARMS = ('predicted_future_change','unexpected_recent_change','confirmed_continuation')
K,LAGS = features.K,features.LAGS


@lru_cache(maxsize=1)
def moment_rows():
    center,scale,_ = features.coordinates()
    by_group = np.zeros((2,len(LAGS),300,300))
    for d in range(4):
        raw,grid = [onset.settled.load(d,k) for k in ('x','time')]
        for a,b in rel.fields.parent.sessions(grid):
            t = np.arange(a+60+d%17,b-60,17)
            if len(t)<3:
                continue
            x = features.state(raw[t],center,scale).reshape(-1,100).astype(float)
            for j,h in enumerate(LAGS):
                old,later = [features.state(raw[t+dt],center,scale).reshape(-1,100) for dt in (-h,h)]
                row = np.column_stack((x,x-old,later-x))
                by_group[d%2,j] += row.T@row/len(row)
    return center,scale,by_group


@lru_cache(maxsize=1)
def coordinates():
    center,scale,by_group = moment_rows()
    params = []
    for halves in by_group.transpose(1,0,2,3):
        gram = halves.mean(0)
        A,B = features.whiten(gram[:200,:200]),features.whiten(gram[200:,200:])
        u,_,v = np.linalg.svd(A.T@gram[:200,200:]@B,full_matrices=False)
        X,Y = A@u[:,:24],B@v[:24].T
        slopes,merits = [],[]
        for g in halves:
            cov = np.diag(X.T@g[:200,200:]@Y)
            varx = np.diag(X.T@g[:200,:200]@X).clip(1e-9)
            vary = np.diag(Y.T@g[200:,200:]@Y).clip(1e-9)
            slopes.append(cov/varx)
            merits.append(cov/np.sqrt(varx*vary))
        ids = np.argsort(np.minimum(*merits))[-K:]
        weight = np.minimum(*slopes)[ids].clip(0)
        params.append((X[:,ids]*weight,Y[:,ids]))
    return center,scale,params


def blocks(raw,grid,p,stride=1,offset=0):
    center,scale,pars = coordinates()
    for a,b in rel.fields.parent.sessions(grid):
        times = np.arange(a+offset,b,stride)
        for lo in range(0,len(times),180):
            t = times[lo:lo+180]
            now = features.state(raw[t],center,scale).astype(float)
            estimates,errors = [],[]
            for h,(W,Y) in zip(LAGS,pars):
                old,older = [features.state(raw[np.maximum(t-dt,a)],center,scale).astype(float) for dt in (h,2*h)]
                estimate = now@W[:100]+(now-old)@W[100:]
                previous = old@W[:100]+(old-older)@W[100:]
                estimates.append(estimate)
                errors.append((now-old)@Y-previous)
            f,e = np.concatenate(estimates,2),np.concatenate(errors,2)
            yield t,np.concatenate((p[t],f,e,f*np.tanh(e)),axis=2)


@lru_cache(maxsize=12)
def record(day):
    return features.score_record(day,blocks)


def train(end):
    return features.fit_rows(np.stack([record(d) for d in range(4,end)]))


def signals(raw,grid,p,bank):
    return features.signals(raw,grid,p,bank,blocks)


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
