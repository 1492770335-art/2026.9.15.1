"""Subtract already-issued shorter forecasts from an older forecast with a known expiry."""
import sys

import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_constant_expiry_stage_news_v1 as prior
import prepare_dense_matched_expiry_stock_pairs_reference_v1 as ref

tower, rel, onset, stages = prior.tower, prior.rel, prior.onset, prior.stages
TARGETS = (0, 1, 2)
ARMS = ('unsettled_installment', 'confirmed_installment', 'newly_revised_installment')
OUT = ref.OUT.parent / 'dense_unsettled_stage_installments_v1'
STAGES = (*ref.model.STAGES, 'unsettled_stage_installments')
D = 12


def stage_streams(day, kind):
    return stages.streams_with_grid(day, kind, prior.prior.SOURCES, ref.OUT)


def installment(change, age, target, pieces):
    remainder = np.zeros(change.shape[:2])
    if len(change) <= age:
        return remainder
    remainder[age:] = change[:-age, :, target]
    for lag, k in pieces:
        remainder[age:] -= change[age-lag:len(change)-lag, :, k]
    return remainder


def design(streams):
    grid, *sources, prediction = streams
    code = tower.curve.codec()
    result = np.zeros((*prediction.shape[:2], D, 3))
    for a, b in rel.fields.parent.sessions(grid):
        forecast = tower.physical(prediction[a:b].astype(float), code)
        for j, (old, new) in enumerate(zip(sources, sources[1:])):
            change = tower.physical(new[a:b].astype(float), code) - tower.physical(old[a:b].astype(float), code)
            change -= change.mean(1, keepdims=True)
            short = installment(change, 15, 1, [(15, 0), (10, 0), (5, 0)])
            medium = installment(change, 40, 2, [(40, 1), (20, 1)])
            forward = installment(change, 20, 2, [(20, 1), (0, 1)])
            current = (change[..., 0], change[..., 1], .5*(change[..., 2]-change[..., 1]))
            for k, (older, fresh) in enumerate(zip((short, medium, forward), current)):
                agree = np.sign(fresh)*np.minimum(abs(fresh), abs(older))*(fresh*older > 0)
                signals = np.stack((older, agree, fresh-older), axis=-1)
                if k == 2:
                    signals[:20] = 0
                elif k == 1:
                    signals[:40] = 0
                else:
                    signals[:15] = 0
                own = change[..., k, None]
                signals -= own*(own*signals).sum(1, keepdims=True)/((own**2).sum(1, keepdims=True)+1e-9)
                result[a:b, :, 3*j:3*j+3, k] = (np.exp(forecast[..., k, None]*code[0]/code[6])
                    *np.expm1(signals*code[0]/code[6])*code[4+k]/code[0])
    return result


def moments(day):
    streams = stage_streams(day, 'rolling')
    x = design(streams)
    p = streams[-1].copy()
    if 8 <= day < 16:
        p[..., 0] += tower.src.prior.base.ref.short_market_changes()[day][:, None]
    y = onset.settled.load(day, 'y')
    result = []
    for k in TARGETS:
        matrix = np.column_stack((np.ones(p.shape[0]*p.shape[1]), p[..., k].ravel(),
                                  y[..., k].ravel(), x[..., k].reshape(-1, D)))
        result.append(matrix.T @ matrix)
    return np.stack(result)


def weights(history, k):
    columns = [np.arange(j, D, 3) for j in range(3)]
    return stages.regularize(history, k, np.zeros((3, D)), columns)


def fit_selected(history, selected):
    return stages.selected_weights(sys.modules[__name__], history, selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams, w):
    p = streams[-1].copy()
    features = design(streams)
    for k in TARGETS:
        if np.any(w[:, k]):
            p[..., k] += (features[..., k] @ w[:, k]).astype(p.dtype)
    return p


if __name__ == '__main__':
    torch.set_num_threads(2)
    train_rolling()
