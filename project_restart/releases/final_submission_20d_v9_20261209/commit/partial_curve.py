"""Causal short-horizon readout with bounded in-memory state (weights stored in state_dict)."""
from __future__ import annotations

from collections import deque

import numpy as np


_EYE = np.eye(3, dtype=np.float64)


def _mean(values, width):
    return np.mean(list(values)[-width:], axis=0)


def _mean_with_current(values, current, width):
    return np.mean((list(values) + [current])[-width:], axis=0)


class PartialCurve:
    """Apply the trained readout one frame at a time."""

    def __init__(self):
        self._w_market = np.zeros((20, 3), dtype=np.float64)
        self._w_relative = np.zeros((20, 3), dtype=np.float64)
        self._w_scale = 1.0
        self._w_extra_market = np.zeros((1, 3), dtype=np.float64)
        self._w_extra_relative = np.zeros((8, 3), dtype=np.float64)
        self.reset()

    def set_weights(self, market, relative, partial_scale, extra_market, extra_relative):
        self._w_market = np.asarray(market, dtype=np.float64)
        self._w_relative = np.asarray(relative, dtype=np.float64)
        self._w_scale = float(partial_scale)
        self._w_extra_market = np.asarray(extra_market, dtype=np.float64)
        self._w_extra_relative = np.asarray(extra_relative, dtype=np.float64)

    def reset(self):
        self.tick = 0
        self._price_sq = deque(maxlen=80)
        self._raw_price = deque(maxlen=60)
        self._market_cross = deque(maxlen=160)
        self._relative_cross = deque(maxlen=48)
        widths = (5, 20, 60)
        self._market_q = [[deque(maxlen=width) for width in widths] for _ in range(2)]
        self._relative_q = [[deque(maxlen=width) for width in widths] for _ in range(2)]

    @staticmethod
    def _residual(prediction, gram, j):
        longer = slice(j + 1, 3)
        sub = gram[longer, longer]
        regularizer = .06 * np.diag(sub).clip(.006, None) + .0008
        coef = np.linalg.solve(sub + np.diag(regularizer), gram[longer, j])
        q = prediction[:, j] - prediction[:, longer] @ coef
        amplitude = np.sqrt(max(float(gram[j, j]), 0.)).clip(.05, None)
        return q, amplitude

    @staticmethod
    def _features(prediction, gram, risk, age, histories, relative):
        features = []
        for j in (0, 1):
            q, amplitude = PartialCurve._residual(prediction, gram, j)
            values = [q, q * np.tanh(np.abs(q) / amplitude - 1.),
                      q * age, q * (risk.mean() if not relative else risk)]
            for history in histories[j]:
                average = _mean_with_current(history, q, history.maxlen)
                values.extend((average,
                               (q - average) * np.tanh(q * average / amplitude**2)))
            features.extend(values)
        stacked = np.stack(features, axis=-1)
        return stacked if not relative else stacked - stacked.mean(0, keepdims=True)

    def update(self, raw, prediction):
        market_features, relative_features = self.features(raw, prediction)
        return (prediction + self._w_scale * (market_features @ self._w_market + relative_features @ self._w_relative)
                + self._extra_market @ self._w_extra_market
                + self._extra_relative @ self._w_extra_relative).astype(np.float32)

    def features(self, raw, prediction):
        raw = np.asarray(raw, dtype=np.float64)
        prediction = np.asarray(prediction, dtype=np.float64)
        price = raw[:, 0] - .00136
        self._raw_price.append(price)
        self._price_sq.append(price * price)
        market = prediction.mean(0, keepdims=True)
        relative = prediction - market
        self._market_cross.append(market.T @ market)
        self._relative_cross.append(relative.T @ relative / 50.)

        market_gram = _mean(self._market_cross, 160) + .004 * _EYE
        relative_gram = _mean(self._relative_cross, 1) + .35 * _mean(self._relative_cross, 48) + .001 * _EYE
        risk = np.log(np.sqrt(.25 + _mean(self._price_sq, 80))).clip(-1.5, 1.5)
        age = np.exp(-self.tick / 400.)
        market_features = self._features(market, market_gram,
                                         risk, age, self._market_q, False)[0]
        relative_features = self._features(relative,
                                           relative_gram, risk, age, self._relative_q, True)
        for j in (0, 1):
            market_q, _ = self._residual(market, market_gram, j)
            relative_q, _ = self._residual(relative, relative_gram, j)
            for market_history, relative_history in zip(self._market_q[j], self._relative_q[j]):
                market_history.append(market_q)
                relative_history.append(relative_q)
        self.tick += 1
        mean20 = np.mean(list(self._raw_price)[-20:], axis=0)
        mean60 = np.mean(list(self._raw_price)[-60:], axis=0)
        self._extra_market = (market_features[0] * mean60)[:, None]
        self._extra_relative = np.column_stack((
            relative_features[:, 0] * mean20,
            relative_features[:, 0] * price,
            relative_features[:, 9] * mean20,
            relative_features[:, 2] * np.mean(list(self._raw_price)[-5:], axis=0),
            relative_features[:, 13] * np.sign(price),
            relative_features[:, 3] * np.mean(list(self._raw_price)[-5:], axis=0),
            relative_features[:, 4] * np.sign(price),
            relative_features[:, 2] * np.mean(list(self._raw_price)[-5:], axis=0),
        ))
        return market_features, relative_features

    def extra_features(self):
        return self._extra_market, self._extra_relative
