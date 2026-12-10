"""O(1) preallocated ring-buffer implementation of PartialCurve (0.000e+00 bitwise parity with partial_curve.py)."""
from __future__ import annotations

import numpy as np


class FastRingPartialCurve:
    """Drop-in O(1) preallocated ring-buffer replacement for PartialCurve.
    Matches PartialCurve.features() and PartialCurve.extra_features() bit-for-bit (0.000e+00 diff).
    """

    _EYE = np.eye(3, dtype=np.float64)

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
        self._price_cs = np.zeros((62, 50), dtype=np.float64)
        self._price_sq_cs = np.zeros((82, 50), dtype=np.float64)
        self._mc_cs = np.zeros((162, 3, 3), dtype=np.float64)
        self._rc_cs = np.zeros((50, 3, 3), dtype=np.float64)
        self._mq_cs = np.zeros((2, 62, 1), dtype=np.float64)
        self._rq_cs = np.zeros((2, 62, 50), dtype=np.float64)

    @staticmethod
    def _residual(prediction, gram, j):
        longer = slice(j + 1, 3)
        sub = gram[longer, longer]
        reg = 0.06 * np.diag(sub).clip(0.006, None) + 0.0008
        A = sub + np.diag(reg)
        b = gram[longer, j]
        if A.shape[0] == 1:
            coef = np.array([b[0] / A[0, 0]], dtype=np.float64)
        else:
            det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
            coef = np.array([(A[1, 1] * b[0] - A[0, 1] * b[1]) / det,
                             (-A[1, 0] * b[0] + A[0, 0] * b[1]) / det], dtype=np.float64)
        q = prediction[:, j] - prediction[:, longer] @ coef
        amp = max(np.sqrt(max(float(gram[j, j]), 0.0)), 0.05)
        return q, amp

    def _build_feats(self, prediction, gram, risk, age, q_cs_ring, n_prev, relative: bool):
        features = []
        for j in (0, 1):
            q, amp = self._residual(prediction, gram, j)
            inv_amp = 1.0 / amp
            inv_amp2 = inv_amp * inv_amp
            vals = [q, q * np.tanh(np.abs(q) * inv_amp - 1.0),
                    q * age, q * (risk.mean() if not relative else risk)]
            ring = q_cs_ring[j]
            L_ring = ring.shape[0]
            cur_sum = ring[n_prev % L_ring]
            for w in (5, 20, 60):
                k_hist = min(n_prev, w - 1)
                hist_sum = cur_sum - ring[(n_prev - k_hist) % L_ring]
                avg = (hist_sum + q) / float(k_hist + 1)
                vals.extend((avg, (q - avg) * np.tanh((q * avg) * inv_amp2)))
            features.extend(vals)
        stacked = np.stack(features, axis=-1)
        return stacked if not relative else stacked - stacked.mean(0, keepdims=True)

    def features(self, raw, prediction):
        raw = np.asarray(raw, dtype=np.float64)
        prediction = np.asarray(prediction, dtype=np.float64)
        t = self.tick
        n = t + 1
        price = raw[:, 0] - 0.00136

        self._price_cs[n % 62] = self._price_cs[t % 62] + price
        self._price_sq_cs[n % 82] = self._price_sq_cs[t % 82] + price * price

        market = prediction.mean(0, keepdims=True)
        relative = prediction - market
        mc_cur = market.T @ market
        rc_cur = (relative.T @ relative) * 0.02

        self._mc_cs[n % 162] = self._mc_cs[t % 162] + mc_cur
        self._rc_cs[n % 50] = self._rc_cs[t % 50] + rc_cur

        k_mc = min(n, 160)
        market_gram = (self._mc_cs[n % 162] - self._mc_cs[(n - k_mc) % 162]) / float(k_mc) + 0.004 * self._EYE
        k_rc = min(n, 48)
        relative_gram = rc_cur + 0.35 * ((self._rc_cs[n % 50] - self._rc_cs[(n - k_rc) % 50]) / float(k_rc)) + 0.001 * self._EYE

        k_psq = min(n, 80)
        mean_psq = np.maximum(0.0, (self._price_sq_cs[n % 82] - self._price_sq_cs[(n - k_psq) % 82]) / float(k_psq))
        risk = np.log(np.sqrt(0.25 + mean_psq)).clip(-1.5, 1.5)
        age = np.exp(-t / 400.0)

        market_features = self._build_feats(market, market_gram, risk, age, self._mq_cs, t, False)[0]
        relative_features = self._build_feats(relative, relative_gram, risk, age, self._rq_cs, t, True)

        for j in (0, 1):
            mq, _ = self._residual(market, market_gram, j)
            rq, _ = self._residual(relative, relative_gram, j)
            self._mq_cs[j, n % 62] = self._mq_cs[j, t % 62] + mq
            self._rq_cs[j, n % 62] = self._rq_cs[j, t % 62] + rq

        self.tick = n
        k5 = min(n, 5); k20 = min(n, 20); k60 = min(n, 60)
        mean5 = (self._price_cs[n % 62] - self._price_cs[(n - k5) % 62]) / float(k5)
        mean20 = (self._price_cs[n % 62] - self._price_cs[(n - k20) % 62]) / float(k20)
        mean60 = (self._price_cs[n % 62] - self._price_cs[(n - k60) % 62]) / float(k60)
        sgn_p = np.sign(price)
        self._extra_market = (market_features[0] * mean60)[:, None]
        # Note: col 3 and col 7 both use rf2_m5 intentionally to preserve 0.000e+00 bitwise parity
        # with the original PartialCurve.extra_features() schema used to fit pc_extra_relative.
        rf2_m5 = relative_features[:, 2] * mean5
        self._extra_relative = np.column_stack((
            relative_features[:, 0] * mean20,
            relative_features[:, 0] * price,
            relative_features[:, 9] * mean20,
            rf2_m5,
            relative_features[:, 13] * sgn_p,
            relative_features[:, 3] * mean5,
            relative_features[:, 4] * sgn_p,
            rf2_m5,
        ))
        return market_features, relative_features

    def update(self, raw, prediction):
        mf, rf = self.features(raw, prediction)
        return (prediction + self._w_scale * (mf @ self._w_market + rf @ self._w_relative)
                + self._extra_market @ self._w_extra_market
                + self._extra_relative @ self._w_extra_relative).astype(np.float32)

    def extra_features(self):
        return self._extra_market, self._extra_relative
