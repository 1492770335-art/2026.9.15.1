"""Cross-sectional geometry used to initialize expert market loadings."""
from __future__ import annotations

import numpy as np

from experiment_causal_return_basket_v1 import grid, moving_sum
from experiment_multiscale_return_net_v1 import prior

OUT = prior.ART / "factor_exposure_return_v1"


def geometry(end):
    covariance = []
    for day in range(end):
        returns = grid(day)[:, :, 0].astype(float)
        observations = moving_sum(returns, 40)[39::40]
        covariance.append(np.cov(observations.T))
    covariance = np.mean(covariance, axis=0)
    beta = covariance.mean(1) / covariance.mean()
    scale = np.sqrt(covariance.diagonal())
    centered = covariance - np.outer(beta, beta) * covariance.mean()
    std = np.sqrt(centered.diagonal())
    correlation = centered / np.outer(std, std)
    _, vectors = np.linalg.eigh(correlation)
    projection = (vectors[:, -4:] @ vectors[:, -4:].T) * np.outer(std, 1 / std)
    np.fill_diagonal(projection, 0)
    return beta, scale / scale.mean(), projection
