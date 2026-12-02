"""Causal short-horizon readout with bounded in-memory state."""
from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np


_WEIGHTS = np.load(Path(__file__).with_name("model") / "partial_curve.npz")
_MARKET = _WEIGHTS["market"].astype(np.float64)
_RELATIVE = _WEIGHTS["relative"].astype(np.float64)
_PARTIAL_SCALE = float(_WEIGHTS["partial_scale"]) if "partial_scale" in _WEIGHTS.files else 1.0
_EXTRA_MARKET = (_WEIGHTS["extra_market"] if "extra_market" in _WEIGHTS.files
                 else np.zeros((1, 3))).astype(np.float64)
_EXTRA_RELATIVE = (_WEIGHTS["extra_relative"] if "extra_relative" in _WEIGHTS.files
                   else np.zeros((8, 3))).astype(np.float64)
_EYE = np.eye(3, dtype=np.float64)


def _mean(values, width):
    return np.mean(list(values)[-width:], axis=0)


def _mean_with_current(values, current, width):
    return np.mean((list(values) + [current])[-width:], axis=0)


class PartialCurve:
    """Apply the trained readout one frame at a time."""

    def __init__(self):
        self.reset()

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
        return (prediction + _PARTIAL_SCALE * (market_features @ _MARKET + relative_features @ _RELATIVE)
                + self._extra_market @ _EXTRA_MARKET
                + self._extra_relative @ _EXTRA_RELATIVE).astype(np.float32)

    def features(self, raw, prediction):
        """Return the causal design matrices and advance the online state.

        Training uses this method to fit the two readouts without persisting
        per-frame predictions.  The state transition is intentionally shared
        with ``update`` so fitted weights and deployed inference see the same
        feature stream.
        """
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
        """Return the additional causal state interactions used by the readout."""
        return self._extra_market, self._extra_relative
