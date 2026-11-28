"""Forecast from cross-stock signals that persist or change on retraining two experts.

Run this module with --prepare to fit the two six-day checkpoints before rolling evaluation.
"""
import sys
import experiment_dense_market_conditional_graph_risk_v1
import numpy as np
import torch

import experiment_dense_hedged_expert_maturities_v1 as base

tower, ref, rel, onset = base.tower, base.ref, base.rel, base.onset
TARGETS = (1, 2)
D = 9
ARMS = ('persistent_across_fits', 'replicated_training_update', 'persistent_plus_update')
STAGES = ('bid_ask_and_event_two_training_cutoffs', 'stage_revision_dynamics')
OUT = base.ROOT / 'dense_cross_vintage_expert_updates_v1'


def prepare_six_day_checkpoints():
    for module in (base.family.side, base.family.event):
        if not (module.OUT/'net_6.pth').is_file():
            model = module.train(6)
            del model
            torch.cuda.empty_cache()


def cutoffs(day):
    if day < 8:
        return 4, 6
    if day < 12:
        return 4, 8
    return 8, (12 if day < 16 else 16)


def stage_streams(day, kind):
    grid, parent = base.stages.streams_with_grid(day, kind, (), ref.OUT)
    raw = onset.settled.load(day, 'x')[:len(grid)]
    pair = cutoffs(day)
    assert max(pair) <= day
    forecasts = [base.expert(module, end)(raw) for end in pair for module in base.MODELS]
    anchor = base.path.read_p(day) if kind == 'rolling' else parent
    return [*forecasts, anchor, parent]


def shared(x, y):
    return np.where(x*y > 0, np.sign(x)*np.minimum(abs(x), abs(y)), 0.)


def design(streams):
    *predictions, q, parent = streams
    factors = np.empty((*parent.shape[:2], D))
    for start in range(0, len(q), 180):
        sl = slice(start, start+180)
        anchor = q[sl].astype(float)
        inv, ctrl = base.path.hedge(anchor, np.ones(anchor.shape[:2], bool))
        sd = np.sqrt(np.var(anchor, axis=1, keepdims=True)+.004)
        residuals = []
        for p in predictions:
            value = p[sl].astype(float)
            ratio = sd / np.sqrt(np.var(value, axis=1, keepdims=True)+.004)
            residuals.append(base.path.residual(value, inv, ctrl)*ratio.clip(.6, 1.8))
        old_event, old_side, new_event, new_side = residuals
        persistent = (shared(old_event, new_event)+shared(old_side, new_side))*.5
        changes = (new_event-old_event, new_side-old_side)
        confirmed = shared(*changes)
        average = (changes[0]+changes[1])*.5
        factors[sl] = base.path.residual(np.concatenate((persistent, confirmed, average), axis=2), inv, ctrl)
    return factors


def moments(day):
    return base.stages.stage_moments(sys.modules[__name__], day)


def weights(history, target):
    coef = np.zeros((len(ARMS), D))
    groups = (np.arange(3), np.arange(3, 6), np.arange(D))
    return base.stages.regularize(history, TARGETS.index(target), coef, groups)


def fit_selected(history, selected):
    return base.stages.selected_weights(sys.modules[__name__], history, selected)


def predict(streams, w):
    parent = streams[-1].copy()
    parent[..., 1:] += (design(streams) @ w).astype(parent.dtype)
    return parent


def train_rolling():
    base.stages.early.run_rolling(sys.modules[__name__])


if __name__ == '__main__':
    torch.set_num_threads(2)
    if sys.argv[1:] == ['--prepare']:
        prepare_six_day_checkpoints()
    else:
        train_rolling()
