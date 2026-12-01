"""Cross-asset exposure initialization used by both neural experts."""
from __future__ import annotations

import numpy as np

import experiment_multiscale_return_net_v1 as v1
from experiment_causal_return_basket_v1 import moving_sum

prior = v1.prior


def exposure(end):
    covariance = []
    for day in range(end):
        returns = moving_sum(v1.grid(day)[:, :, 0].astype(float), 30)[29::30]
        covariance.append(np.cov(returns.T))
    covariance = np.mean(covariance, axis=0)
    scale = np.sqrt(covariance.diagonal())
    correlation = covariance / np.outer(scale, scale)
    _, vectors = np.linalg.eigh(correlation)
    return vectors[:, -6:].T / np.sqrt(50), scale / scale.mean()
