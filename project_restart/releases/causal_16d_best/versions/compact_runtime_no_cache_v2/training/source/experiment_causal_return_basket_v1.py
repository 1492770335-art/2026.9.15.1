"""Causal raw-price helpers used by the compact expert trainers."""
from __future__ import annotations

import numpy as np

from runtime_context import prior

OUT = prior.ART / "causal_return_basket_v1"


def grid(day):
    """Return one raw day through the in-memory dataset patched by the runner."""
    if prior.grid is None:
        raise RuntimeError("raw dataset is not attached")
    return prior.grid(day)


def moving_sum(x, width):
    prefix = np.concatenate((np.zeros_like(x[:1]), x.cumsum(0, dtype=np.float64)))
    end = np.arange(1, len(x) + 1)
    return prefix[end] - prefix[np.maximum(0, end - width)]


def basket(train_end):
    covariance = np.zeros((50, 50))
    for day in range(train_end):
        returns = grid(day)[:, :, 0].astype(float)
        blocks = moving_sum(returns, 20)[19::20]
        covariance += np.cov(blocks.T)
    scale = np.sqrt(np.diag(covariance))
    correlation = covariance / np.outer(scale, scale)
    np.fill_diagonal(correlation, 0)
    correlation = np.maximum(correlation, 0) ** 2
    return correlation / np.maximum(1e-8, correlation.sum(1, keepdims=True))
