"""Condition long-horizon exposure on the variance and serial dependence of matured short errors."""
import sys

import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_maturity_transfer_of_live_prices_reference_v1 as ref

stages, tower, onset, rel = ref.model.stages, ref.model.tower, ref.model.onset, ref.model.rel
TARGETS = (2,)
ARMS = ('relative_variance', 'four_installment_persistence', 'twelve_installment_persistence')
D = 3 * len(ARMS)
STAGES = (*ref.model.STAGES, 'short_error_variance_ratio')
OUT = ref.OUT.parent / 'dense_short_error_variance_ratio_v1'


def stage_streams(day, kind):
    p = ref.read_p(day) if kind == 'rolling' else np.load(ref.OUT / f'{kind}_{day}.npy')
    return [onset.settled.load(day, key)[:len(p)] for key in ('x', 'time')] + [p]


def persistence(error, valid, count):
    # Consecutive five-tick installments share no price increments.
    total = np.zeros_like(error)
    energy = np.zeros_like(error)
    eligible = valid.copy()
    for i in range(count):
        lag = 5 * i
        end = len(error) - lag
        if end <= 0:
            return np.zeros_like(error)
        total[lag:] += error[:end]
        energy[lag:] += error[:end] ** 2
        eligible[:lag] = False
        eligible[lag:] &= valid[:end]
    cross = stages.moving((total**2 - energy) * eligible, 160)
    scale = stages.moving(energy * eligible, 160)
    return np.tanh(cross / (scale + .002 * count))


def design(streams):
    raw, grid, p = streams
    out = np.zeros((*p.shape[:2], D))
    code = tower.curve.codec()
    for a, b, move, ok in tower.src.event.sessions(raw, grid):
        quotes = tower.physical(p[a:b].astype(float), code)
        price = move.cumsum(0)
        gaps = np.vstack((np.zeros(50, int), (~ok).cumsum(0)))
        error = np.zeros_like(price, dtype=float)
        valid = np.zeros_like(ok)
        valid[5:] = gaps[6:] == gaps[:-6]
        error[5:] = price[5:] - price[:-5] - quotes[:-5, :, 0]
        error = np.where(valid, error, 0.)
        error -= valid * error.sum(1, keepdims=True) / valid.sum(1, keepdims=True).clip(1)
        fast = stages.moving(error**2, 80)
        slow = stages.moving(error**2, 480)
        regimes = [np.tanh(np.log((fast + .002) / (slow + .002))),
                   persistence(error, valid, 4), persistence(error, valid, 12)]
        legs = np.diff(quotes, axis=2, prepend=0.)
        legs -= legs.mean(1, keepdims=True)
        jacobian = np.exp(quotes[..., 2] * code[0] / code[6])
        for j, regime in enumerate(regimes):
            adjustment = legs * regime[..., None]
            adjustment -= adjustment.mean(1, keepdims=True)
            out[a:b, :, 3*j:3*j+3] = adjustment * jacobian[..., None]
    return out


def weights(history, k):
    groups = np.arange(D).reshape(len(ARMS), 3)
    return stages.regularize(history, TARGETS.index(k), np.zeros((len(ARMS), D)), groups)


def moments(day):
    return stages.stage_moments(sys.modules[__name__], day)


def fit_selected(history, selected):
    return stages.selected_weights(sys.modules[__name__], history, selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams, w):
    p = streams[-1].copy()
    p[..., 2] += (design(streams) @ w[:, 0]).astype(p.dtype)
    return p


if __name__ == '__main__':
    torch.set_num_threads(2)
    train_rolling()
