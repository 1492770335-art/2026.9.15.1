"""Training-only cross-sectional and market geometry helpers accepting arbitrary training day lists."""
from __future__ import annotations

from typing import Sequence
import numpy as np

SCALE = np.array([0.559, 0.272, 0.161], dtype=np.float32)
ALPHA_EWMA = 2.0 / 65.0
SIDE_FIELDS = (41, 43, 50, 52, 54, 56, 79, 42, 44, 51, 53, 55, 57, 80)


def _as_days(days_or_end: int | Sequence[int]) -> list[int]:
    if isinstance(days_or_end, int):
        return list(range(days_or_end))
    return list(days_or_end)


def moving_sum(x: np.ndarray, width: int) -> np.ndarray:
    prefix = np.concatenate((np.zeros_like(x[:1], dtype=np.float64), x.cumsum(0, dtype=np.float64)))
    end = np.arange(1, len(x) + 1)
    return prefix[end] - prefix[np.maximum(0, end - width)]


def basket_graph(dataset, train_days: int | Sequence[int]) -> np.ndarray:
    """20-step return squared-correlation peer basket strictly on train_days."""
    covariance = np.zeros((50, 50), dtype=np.float64)
    for day in _as_days(train_days):
        returns = dataset.grid(day)[:, :, 0].astype(np.float64)
        blocks = moving_sum(returns, 20)[19::20]
        covariance += np.cov(blocks.T)
    scale = np.sqrt(np.maximum(np.diag(covariance), 1e-12))
    correlation = covariance / np.outer(scale, scale)
    np.fill_diagonal(correlation, 0.0)
    correlation = np.maximum(correlation, 0.0) ** 2
    return correlation / np.maximum(1e-8, correlation.sum(1, keepdims=True))


def factor_projectors(dataset, train_days: int | Sequence[int]) -> np.ndarray:
    """Two orthogonal 2-factor cross-sectional projectors strictly on train_days."""
    covariance = np.zeros((50, 50), dtype=np.float64)
    for day in _as_days(train_days):
        returns = dataset.grid(day)[:, :, 0].astype(np.float64)
        blocks = moving_sum(returns, 20)[19::20]
        blocks = blocks - blocks.mean(axis=1, keepdims=True)
        covariance += blocks.T @ blocks / len(blocks)
    _, vecs = np.linalg.eigh(covariance)
    p1 = vecs[:, -2:] @ vecs[:, -2:].T
    p2 = vecs[:, -4:-2] @ vecs[:, -4:-2].T
    return np.stack((p1, p2), axis=0).astype(np.float32)


def exposure(dataset, train_days: int | Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Top-6 cross-asset correlation eigenvectors on 30-step returns strictly on train_days."""
    covs = []
    for day in _as_days(train_days):
        returns = moving_sum(dataset.grid(day)[:, :, 0].astype(np.float64), 30)[29::30]
        covs.append(np.cov(returns.T))
    covariance = np.mean(covs, axis=0)
    scale = np.sqrt(np.maximum(covariance.diagonal(), 1e-12))
    correlation = covariance / np.outer(scale, scale)
    _, vectors = np.linalg.eigh(correlation)
    return (vectors[:, -6:].T / np.sqrt(50.0)).astype(np.float32), (scale / scale.mean()).astype(np.float32)


def return_geometry(dataset, train_days: int | Sequence[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stock market beta, relative vol scale, and 4-factor projection strictly on train_days."""
    covs = []
    for day in _as_days(train_days):
        returns = dataset.grid(day)[:, :, 0].astype(np.float64)
        observations = moving_sum(returns, 40)[39::40]
        covs.append(np.cov(observations.T))
    covariance = np.mean(covs, axis=0)
    beta = covariance.mean(1) / max(float(covariance.mean()), 1e-12)
    scale = np.sqrt(np.maximum(covariance.diagonal(), 1e-12))
    centered = covariance - np.outer(beta, beta) * covariance.mean()
    std = np.sqrt(np.maximum(centered.diagonal(), 1e-12))
    correlation = centered / np.outer(std, std)
    _, vectors = np.linalg.eigh(correlation)
    projection = (vectors[:, -4:] @ vectors[:, -4:].T) * np.outer(std, 1.0 / std)
    np.fill_diagonal(projection, 0.0)
    return beta.astype(np.float32), (scale / scale.mean()).astype(np.float32), projection.astype(np.float32)


def quote_lattice_geometry(dataset, train_days: int | Sequence[int]) -> dict[str, np.ndarray]:
    """Estimate quote tick size, spread spacing, and depth quantiles strictly on train_days."""
    days = _as_days(train_days)[:4]
    tick, depth, spacing = [], [], []
    for d in days:
        raw = dataset.grid(d)
        r = np.abs(raw[:, :, 0].astype(np.float64) - 0.00136)
        tick.append([np.quantile(a[a > 0.018], 0.07) if np.any(a > 0.018) else 0.05 for a in r.T])
        depth.append(np.arcsinh(raw[d % 11 :: 11, :, SIDE_FIELDS].astype(np.float32)).reshape(-1, len(SIDE_FIELDS)))
        u = np.unique(raw[:, :, 39].astype(np.float64))
        diff_u = np.diff(u[:15]) if len(u) > 1 else np.array([1.0])
        spacing.append([u[0], float(np.median(diff_u))])
    center, high = np.quantile(np.concatenate(depth), [0.5, 0.85], axis=0)
    return {
        "tick": np.median(tick, axis=0).astype(np.float32),
        "spacing": np.median(spacing, axis=0).astype(np.float32),
        "center": center.astype(np.float32),
        "scale": (high - center).clip(0.09, None).astype(np.float32),
    }


def opening_norm_stats(dataset, train_days: int | Sequence[int]) -> tuple[np.ndarray, np.ndarray, float]:
    """Global continuous feature mean/std and f000 RMS reference strictly on train_days."""
    days = _as_days(train_days)[:4]
    n = 0
    total = np.zeros(83, dtype=np.float64)
    squares = np.zeros(83, dtype=np.float64)
    f0_sq = 0.0
    f0_n = 0
    for d in days:
        x = dataset.grid(d)
        block = np.asarray(x[::16, :, :83], dtype=np.float64).reshape(-1, 83)
        n += len(block)
        total += block.sum(0)
        squares += (block * block).sum(0)
        r0 = x[::16, :, 0].astype(np.float64)
        f0_sq += float(np.square(r0).sum())
        f0_n += r0.size
    mu = total / n
    sd = np.sqrt(np.maximum(squares / n - mu * mu, 1e-6))
    scale_ref = float(np.sqrt(f0_sq / f0_n))
    return mu.astype(np.float32), sd.astype(np.float32), scale_ref


def causal_normalize_day(raw: np.ndarray, mu: np.ndarray, sd: np.ndarray) -> np.ndarray:
    """Exact day-level causal EWMA(64) normalization matching commit/opening_blocks.py."""
    out = np.empty(raw.shape, dtype=np.float16)
    mean = np.broadcast_to(mu.astype(np.float32), (50, 83)).copy()
    var = np.broadcast_to((sd * sd).astype(np.float32), (50, 83)).copy()
    floor = np.broadcast_to((0.25 * sd * sd).astype(np.float32), (50, 83))
    for tick in range(len(raw)):
        current = raw[tick, :, :83].astype(np.float32)
        diff = current - mean
        z = (diff / np.sqrt(np.maximum(var, floor))).clip(-6.0, 6.0)
        out[tick, :, :83] = z.astype(np.float16)
        out[tick, :, 83:] = raw[tick, :, 83:].astype(np.float16)
        mean = mean + ALPHA_EWMA * diff
        var = (1.0 - ALPHA_EWMA) * var + ALPHA_EWMA * diff * diff
    return out


def causal_scale_day(raw: np.ndarray, ref: float) -> np.ndarray:
    """Exact day-level causal RMS scale matching commit/opening_panel.py."""
    x0 = raw[:, :, 0].astype(np.float16).astype(np.float64)
    state = np.full(50, ref * ref, dtype=np.float64)
    scale = np.empty((len(raw), 50), dtype=np.float32)
    for t in range(len(raw)):
        state = state + ALPHA_EWMA * (x0[t] * x0[t] - state)
        scale[t] = np.clip(np.sqrt(state) / ref, 0.5, 2.0).astype(np.float32)
    return scale


def opening_peer_graph(dataset, train_days: int | Sequence[int]) -> np.ndarray:
    """Train-only top-8 softmax y2 stock-relative correlation graph."""
    daily = []
    for d in _as_days(train_days):
        y = dataset.labels(d)[:, :, 2].astype(np.float64)
        y = y - y.mean(1, keepdims=True)
        daily.append(np.nan_to_num(np.corrcoef(y.T)))
    c = np.mean(daily, axis=0)
    np.fill_diagonal(c, -2.0)
    ids = np.argsort(c, axis=1)[:, -8:]
    values = np.take_along_axis(c, ids, axis=1)
    weights = np.exp((values - values.max(1, keepdims=True)) / 0.1)
    weights /= weights.sum(1, keepdims=True)
    graph = np.zeros((50, 50), dtype=np.float32)
    np.put_along_axis(graph, ids, weights.astype(np.float32), 1)
    return graph


def spectral_projector(dataset, train_days: int | Sequence[int]) -> np.ndarray:
    """Top-4 stock-relative y2 eigenvector projector strictly on train_days."""
    cov = np.zeros((50, 50), dtype=np.float64)
    for d in _as_days(train_days):
        y = dataset.labels(d)[:, :, 2].astype(np.float64)
        y = y - y.mean(1, keepdims=True)
        cov += y.T @ y / len(y)
    axes = np.linalg.eigh(cov)[1][:, -4:]
    return (axes @ axes.T).astype(np.float32)


def compounded_settlement_geometry(dataset, train_days: int | Sequence[int]) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit missing-quote template, compounding rate k, and horizon linear map strictly on train_days."""
    days = _as_days(train_days)
    tpl_days = days[:8]
    samples = np.concatenate([dataset.grid(d)[d % 21 :: 21].reshape(-1, 100) for d in tpl_days])
    rows, counts = np.unique(samples, axis=0, return_counts=True)
    missing_row = rows[counts.argmax()].astype(np.float16)

    def compound(raw, k):
        r = raw[:, :, 0].astype(np.float64) - 0.00136
        return np.vstack((np.zeros_like(r[:1]), np.log1p(k * r).cumsum(0)))

    def span(log_price, t, h, k):
        return np.expm1(log_price[t + h + 1] - log_price[t + 1]) / k

    H = (5, 20, 60)
    fit_rows = []
    for d in days[:4]:
        raw = dataset.grid(d)
        valid = ~np.all(raw == missing_row, axis=2)
        miss = np.vstack((np.zeros((1, 50), dtype=int), (~valid).cumsum(0)))
        y = dataset.labels(d)
        t = np.arange(d % 13, len(raw) - 60, 13)
        good = (miss[t + 61] - miss[t]) == 0
        fit_rows.append((raw, t, y[t], good))

    def estimate(k):
        xs = [[] for _ in H]
        ys = [[] for _ in H]
        for raw, t, y, ok in fit_rows:
            price = compound(raw, k)
            for j, h in enumerate(H):
                xs[j].append(span(price, t, h, k)[ok])
                ys[j].append(y[:, :, j][ok])
        coef = []
        loss = 0.0
        for a, b in zip(xs, ys):
            x_v = np.concatenate(a)
            y_v = np.concatenate(b)
            use = np.abs(x_v) < 65.0
            mat = np.column_stack((np.ones(int(use.sum())), x_v[use]))
            w = np.linalg.lstsq(mat, y_v[use], rcond=None)[0]
            e = y_v[use] - mat @ w
            loss += float(np.minimum(e * e, 0.008 ** 2).mean())
            coef.append(w)
        return loss, np.asarray(coef, dtype=np.float64)

    lo, hi = 0.0003, 0.0013
    phi = (np.sqrt(5.0) - 1.0) / 2.0
    c = hi - phi * (hi - lo)
    d_pt = lo + phi * (hi - lo)
    fc, _ = estimate(c)
    fd, _ = estimate(d_pt)
    for _ in range(40):
        if fc < fd:
            hi, d_pt, fd = d_pt, c, fc
            c = hi - phi * (hi - lo)
            fc, _ = estimate(c)
        else:
            lo, c, fc = c, d_pt, fd
            d_pt = lo + phi * (hi - lo)
            fd, _ = estimate(d_pt)
    k = 0.5 * (lo + hi)
    _, coeff = estimate(k)
    return float(k), coeff.astype(np.float64), missing_row
