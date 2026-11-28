"""Calibrate fast, slow, and stock-sorted book responses against their excluded-day risk independently."""
import sys
import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_replicated_book_portfolios_v1 as parent

ref, tower, rel, onset, strip = parent.ref, parent.tower, parent.rel, parent.onset, parent.strip
read_p, REFERENCE, TARGETS = parent.read_p, parent.REFERENCE, parent.TARGETS
OUT = REFERENCE.parent / 'dense_separated_book_speeds_v1'
ARMS = ('fast_book_changes','forecast_sorted_book','cross_validated_speeds')
signals = parent.signals


def coefficients(grams,pay):
    cov = grams.mean(0)
    basis = np.eye(len(cov))[:,3:]
    basis[:3] = -parent.base.solve(cov[:3,:3], cov[:3,3:],.08)
    residual = basis.T@cov@basis
    ridge = residual+3*np.diag(residual.diagonal().clip(1e-9))
    return basis@np.linalg.solve(ridge,basis.T@pay.mean(0))


def family(grams, pay):
    # Calibrate the forecast risk and its realised covariance on dates left out of the fit.
    n = len(grams)
    hold = np.arange(n)
    covariances, variances = [], []
    for i in range(n):
        take = hold!=i
        w = coefficients(grams[take],pay[take])
        covariances.append((w*pay[i]).sum(0).mean())
        variances.append((w*(grams[i]@w)).sum(0).mean())
    unit = (np.mean(covariances)-.5*np.std(covariances)/np.sqrt(n))/max(np.mean(variances),1e-14)
    return coefficients(grams,pay)*np.clip(unit,0,1.5)


def train(end):
    grams,pay = zip(*(parent.record(d) for d in range(4,end)))
    grams,pay = np.asarray(grams),np.asarray(pay)
    bank = np.zeros((2,grams.shape[1],50,3))
    for k in range(2):
        avg = pay[...,k].mean(2,keepdims=True)
        relative = pay[...,k]-avg
        for group in range(3):
            ix = np.r_[np.arange(3),np.arange(3+100*group,103+100*group)]
            cov = grams[:,ix][:,:,ix]
            co = family(cov,avg[:,ix])+family(cov,relative[:,ix])
            if group==0:
                bank[k,ix,:,0] = co
            if group==2:
                bank[k,ix,:,1] = co
            bank[k,ix,:,2] += co
    return bank


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
