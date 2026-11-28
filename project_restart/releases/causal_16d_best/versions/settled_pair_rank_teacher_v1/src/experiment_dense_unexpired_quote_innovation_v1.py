"""Compare the remaining part of an earlier quote with the current forecast for the same expiry."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_unsettled_stage_installments_v1 as prior

tower, rel, onset, stages, ref = prior.tower, prior.rel, prior.onset, prior.stages, prior.ref
TARGETS = prior.TARGETS
ARMS = ('quoted_subintervals', 'observed_subintervals', 'agreement_after_settlement')
OUT = ref.OUT.parent/'dense_unexpired_quote_innovation_v1'
STAGES = (*ref.model.STAGES, 'unexpired_quote_innovation')
D = 3


def stage_streams(day, kind):
    p = ref.read_p(day) if kind == 'rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return [onset.settled.load(day, key)[:len(p)] for key in ('x', 'time')] + [p]


def design(streams):
    raw, grid, p = streams
    code = tower.curve.codec()
    result = np.zeros((*p.shape[:2], D, 3))
    for a, b, move, ok in tower.src.event.sessions(raw, grid):
        q = tower.physical(p[a:b].astype(float), code)
        relative = q-q.mean(1, keepdims=True)
        path = move.cumsum(0)
        gaps = np.vstack((np.zeros(50, int), (~ok).cumsum(0)))
        specs = ((15, 1, [(15, 0), (10, 0), (5, 0)]),
                 (40, 2, [(40, 1), (20, 1)]),
                 (20, 2, [(20, 1), (0, 1)]))
        for k, (age, source, pieces) in enumerate(specs):
            if len(q) <= age:
                continue
            current = relative[..., k] if k < 2 else .5*(relative[..., 2]-relative[..., 1])
            valid = gaps[age+1:] == gaps[:len(q)-age]
            def center(v):
                return (v - (valid*v).sum(1, keepdims=True)/valid.sum(1, keepdims=True).clip(1))*valid
            quoted = prior.installment(relative, age, source, pieces)[age:] - current[age:]
            paid = q[:-age, :, source] - (path[age:]-path[:-age])
            if k == 2:
                paid -= q[age:, :, 1]
            quoted, paid = center(quoted), center(paid)-center(current[age:])
            agree = np.sign(quoted)*np.minimum(abs(quoted), abs(paid))*(quoted*paid > 0)
            v = np.stack((quoted, paid, agree), axis=2)
            own = center(relative[age:, :, k])[..., None]
            v -= own*(own*v).sum(1, keepdims=True)/((own**2).sum(1, keepdims=True)+1e-8)
            result[a+age:b, :, :, k] = (np.exp(q[age:, :, k, None]*code[0]/code[6])
                                      *np.expm1(v.clip(-10,10)*code[0]/code[6])*code[4+k]/code[0])
    return result


def moments(day):
    streams = stage_streams(day, 'rolling')
    p = streams[-1].copy()
    if 8 <= day < 16:
        p[..., 0] += tower.src.prior.base.ref.short_market_changes()[day][:, None]
    y = onset.settled.load(day, 'y')
    features = design(streams)
    gram = []
    for k in TARGETS:
        matrix = np.column_stack((np.ones(p.shape[0]*50), p[..., k].ravel(), y[..., k].ravel(),
                                  features[..., k].reshape(-1, D)))
        gram.append(matrix.T@matrix)
    return np.stack(gram)


def weights(history, k):
    return stages.regularize(history, k, np.zeros((D, D)), [np.array([i]) for i in range(D)])


def fit_selected(history, selected):
    return stages.selected_weights(sys.modules[__name__], history, selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams, w):
    p = streams[-1].copy()
    features = design(streams)
    for k in TARGETS:
        if np.any(w[:, k]):
            p[..., k] += (features[..., k]@w[:, k]).astype(p.dtype)
    return p


if __name__ == '__main__':
    torch.set_num_threads(2)
    train_rolling()
