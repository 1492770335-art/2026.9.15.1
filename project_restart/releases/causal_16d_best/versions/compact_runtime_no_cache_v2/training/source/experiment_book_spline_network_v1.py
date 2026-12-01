"""Causal raw order-book features for the phase expert."""
from __future__ import annotations

import numpy as np

from experiment_causal_return_basket_v1 import moving_sum

FIELDS = [0, 5, 7, 10, 11, 12, 13, 14, 16, 18, 20, 21, 22, 23, 24, 25,
          26, 27, 28, 29, 30, 31, 32, 34, 36, 37, 38, 39, 40, 41, 42,
          43, 46, 48, 50, 51, 52, 53, 54, 55, 56, 57, 60, 64, 68, 72,
          74, 75, 76, 77, 78, 79, 80, 81, 82]


def features(raw, ticks):
    returns = raw[:, :, 0].astype(float) - .00136
    length = len(raw)
    state = np.arcsinh(raw[:, :, FIELDS].astype(np.float32))
    prefix = np.concatenate((np.zeros_like(state[:1], dtype=float), state.cumsum(0, dtype=float)))
    parts = [np.arcsinh(raw[ticks, :, :83].astype(np.float32)),
             raw[ticks, :, 83:].astype(np.float32) - 1]
    for width in (5, 24, 120):
        left = np.maximum(0, ticks + 1 - width)
        average = (prefix[ticks + 1] - prefix[left]) / (ticks + 1 - left)[:, None, None]
        parts.append((state[ticks] - average).astype(np.float32))
    volatility = np.sqrt((8 + moving_sum(returns * returns, 96)) /
                         (np.minimum(np.arange(length) + 1, 96) + 8)[:, None]).clip(.45, 4)
    tail = [np.log(volatility[ticks])]
    for width in (5, 20, 60, 240):
        movement = moving_sum(returns, width)[ticks] / np.sqrt(width)
        tail.extend((np.arcsinh(movement),
                     np.arcsinh((movement - movement.mean(1, keepdims=True)) /
                                volatility[ticks])))
    tail.append(np.broadcast_to(np.exp(-ticks / 300)[:, None], volatility[ticks].shape))
    parts.append(np.stack(tail, axis=2).astype(np.float32))
    return np.concatenate(parts, axis=2).clip(-10, 10).astype(np.float16), volatility[ticks].astype(np.float32)
