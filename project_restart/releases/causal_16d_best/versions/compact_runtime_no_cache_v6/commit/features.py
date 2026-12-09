"""Stream event, phase, and intraday sequence states and construct readout features."""
import numpy as np

EVENT_LAGS = np.array([48, 32, 20, 12, 8, 5, 3, 2, 1, 0])
LONG_EVENT_LAGS = np.array([80, 52, 34, 22, 14, 9, 6, 4, 2, 1, 0])
FIELDS = [
    0, 5, 7, 10, 11, 12, 13, 14, 16, 18, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 34, 36, 37, 38, 39, 40, 41, 42,
    43, 46, 48, 50, 51, 52, 53, 54, 55, 56, 57, 60, 64, 68, 72,
    74, 75, 76, 77, 78, 79, 80, 81, 82,
]
SEQ_FIELDS = [
    0, 7, 10, 11, 14, 16, 20, 23, 26, 34, 36, 38, 39, 40, 41, 42,
    50, 51, 54, 55, 60, 64, 72, 74, 77, 78,
]
QUOTE = [0, 20, 23, 26, 38, 39, 41, 42]
LAGS = np.array([1, 5, 15, 20, 40, 55, 60])
HORIZONS = np.array([5, 20, 60])
SCALE = np.array([0.559, 0.272, 0.161])
EVENT_RING = 81


class BookState:
    def __init__(self):
        self.tick = -1
        self.last = None
        self.stock = np.arange(50)
        self.count = np.zeros(50, int)
        self.total = np.zeros((241, 50))
        self.squares = np.zeros((97, 50))
        self.frames = np.zeros((EVENT_RING, 50, 109), np.float16)
        self.times = np.zeros((EVENT_RING, 50), int)
        self.prices = np.zeros((EVENT_RING, 50), np.float32)
        self.market = np.zeros((EVENT_RING, 50), np.float32)
        self.issued = np.zeros((61, 50, 3), np.float32)

    def _gather_events(self, lags, t, price):
        slots = (self.count[:, None] - lags).clip(0) % EVENT_RING
        stocks = self.stock[:, None]
        elapsed = (t - self.times[slots, stocks]).astype(np.float32)
        own = price[:, None] - self.prices[slots, stocks]
        drift = price.mean() - self.market[slots, stocks]
        context = np.stack(
            (
                np.log1p(elapsed) / 4.0,
                np.arcsinh(own),
                np.arcsinh(drift),
                np.arcsinh((drift - own) / np.sqrt(1.0 + elapsed)),
            ),
            axis=2,
        )
        return np.concatenate((self.frames[slots, stocks], context), axis=-1).astype(np.float32)

    def observe(self, x):
        x = x.astype(np.float16)
        self.tick += 1
        t = self.tick
        n = t + 1
        r = x[:, 0].astype(float) - 0.00136
        self.total[n % 241] = self.total[t % 241] + r
        self.squares[n % 97] = self.squares[t % 97] + r * r

        def move(h):
            return self.total[n % 241] - self.total[max(0, n - h) % 241]

        vol = np.sqrt((5.0 + self.squares[n % 97] - self.squares[max(0, n - 96) % 97]) / (min(n, 96) + 5.0)).clip(0.35, 4.0)
        spans = []
        for h in (5, 20, 60, 240):
            m = move(h) / np.sqrt(h)
            spans.extend((np.arcsinh(m / vol), np.arcsinh(m.mean() - m)))
        frame = np.concatenate(
            (
                np.arcsinh(x[:, :83].astype(np.float32)),
                x[:, 83:].astype(np.float32) - 1.0,
                np.stack([*spans, np.log(vol)], axis=1),
            ),
            axis=1,
        ).astype(np.float16)
        quote = x[:, QUOTE]
        change = np.ones(50, bool) if self.last is None else (quote != self.last).any(1)
        if t:
            self.count += change
        self.last = quote.copy()
        stocks = self.stock[change]
        slot = self.count[change] % EVENT_RING
        price = self.total[n % 241].astype(np.float32)
        self.frames[slot, stocks] = frame[stocks]
        self.times[slot, stocks] = t
        self.prices[slot, stocks] = price[stocks]
        self.market[slot, stocks] = price.mean()
        events = self._gather_events(EVENT_LAGS, t, price)
        long_events = self._gather_events(LONG_EVENT_LAGS, t, price)
        disc = np.clip(np.rint(x[:, 83:100].astype(np.float32)), 0, 2).astype(np.int64)
        return frame.astype(np.float32), events, vol.astype(np.float32).clip(0.5, 3.0), long_events, disc

    def phase_inputs(self, raw):
        n = self.tick + 1
        if self.tick == 0:
            self.phase_sums = np.zeros((121, 50, len(FIELDS)), np.float64)
        x = raw.astype(np.float16).astype(np.float32)
        z = np.arcsinh(x[:, FIELDS])
        self.phase_sums[n % 121] = self.phase_sums[(n - 1) % 121] + z
        parts = [np.arcsinh(x[:, :83]), x[:, 83:] - 1.0]
        for h in (5, 24, 120):
            avg = (self.phase_sums[n % 121] - self.phase_sums[max(n - h, 0) % 121]) / min(n, h)
            parts.append((z - avg).astype(np.float32))
        squared = self.squares[n % 97] - self.squares[max(0, n - 96) % 97]
        vol = np.sqrt((8.0 + squared) / (min(n, 96) + 8.0)).clip(0.45, 4.0)
        tail = [np.log(vol)]
        for h in (5, 20, 60, 240):
            r = (self.total[n % 241] - self.total[max(n - h, 0) % 241]) / np.sqrt(h)
            tail.extend((np.arcsinh(r), np.arcsinh((r - r.mean()) / vol)))
        tail.append(np.full(50, np.exp(-self.tick / 300.0)))
        parts.append(np.stack(tail, axis=1).astype(np.float32))
        return np.concatenate(parts, axis=1).clip(-10.0, 10.0).astype(np.float16).astype(np.float32), vol.astype(np.float32)

    def seq_inputs(self, raw):
        """O(1) per-tick causal feature vector for IntradaySeqNet matching batch training exactly."""
        t = self.tick
        n = t + 1
        x = raw.astype(np.float16).astype(np.float32)
        squared = self.squares[n % 97] - self.squares[max(0, n - 96) % 97]
        vol = np.sqrt((6.0 + squared) / (min(n, 96) + 6.0)).clip(0.4, 4.0)
        extra = [np.log(vol)]
        for h in (5, 20, 60, 180):
            mv = (self.total[n % 241] - self.total[max(0, n - h) % 241]) / np.sqrt(h)
            m_mean = mv.mean()
            m_std = max(float(mv.std()), 0.05)
            extra.append(np.arcsinh(mv / vol))
            extra.append(np.clip((mv - m_mean) / m_std, -4.0, 4.0))
        cum = self.total[n % 241] / np.sqrt(float(n))
        cum_rel = (cum - cum.mean()) / max(float(cum.std()), 0.05)
        extra.append(np.arcsinh(cum))
        extra.append(np.clip(cum_rel, -4.0, 4.0))
        tf = float(t)
        phase = np.array(
            [
                np.exp(-tf / 300.0),
                tf / 4680.0,
                1.0 if t >= 2401 else 0.0,
                np.sin(2.0 * np.pi * tf / 2400.0),
                np.cos(2.0 * np.pi * tf / 2400.0),
            ],
            dtype=np.float32,
        )
        phase_b = np.broadcast_to(phase[None, :], (50, 5))
        sub = np.arcsinh(x[:, SEQ_FIELDS])
        sub_z = np.clip((sub - sub.mean(axis=0, keepdims=True)) / np.maximum(sub.std(axis=0, keepdims=True), 0.05), -4.0, 4.0)
        cont = np.concatenate(
            (
                np.arcsinh(x[:, :83]),
                sub_z,
                np.stack(extra, axis=-1).astype(np.float32),
                phase_b,
            ),
            axis=-1,
        ).clip(-10.0, 10.0).astype(np.float16).astype(np.float32)
        return cont, vol.astype(np.float32).clip(0.5, 3.0)

    def readout(self, p, x, graph):
        t = self.tick
        self.issued[t % 61] = p
        history = self.issued[np.maximum(t - LAGS, 0) % 61]
        move = self.total[(t + 1) % 241] - self.total[(np.maximum(t - LAGS, 0) + 1) % 241]
        return design(p[None], history[None], move[None], np.array([t]), x[None], graph)


def design(p, history, move, ticks, raw, graph):
    """All gathers point to the issue tick or an earlier tick in the same day."""
    components = [p, np.tanh(0.65 * np.arcsinh(raw.astype(np.float16).astype(np.float32)))]
    peer = []
    for i, lag in enumerate(LAGS):
        elapsed = np.minimum(ticks, lag)[:, None, None]
        change = p - history[:, i]
        path = move[:, i, :, None]
        surprise = np.arcsinh((path - np.minimum(1, elapsed / HORIZONS) * history[:, i] / SCALE) / np.sqrt(1 + elapsed))
        components.extend((change, surprise))
        if lag in (5, 20, 60):
            peer.extend((graph @ change - change, graph @ surprise - surprise))
    for short, long in ((0, 1), (1, 2), (0, 2)):
        lag = HORIZONS[long] - HORIZONS[short]
        i = int(np.flatnonzero(LAGS == lag)[0])
        aligned = SCALE[short] * (history[:, i, :, long] / SCALE[long] - move[:, i]) - p[:, :, short]
        components.append(np.where(ticks[:, None] >= lag, aligned, 0)[..., None])
    return tuple(np.concatenate(parts, axis=-1).clip(-12, 12).astype(np.float32) for parts in (components, peer))


def phase_features(phase, p, graph, ticks):
    delta = phase - p
    return np.concatenate((delta, graph @ delta, delta * np.exp(-ticks[:, None, None] / 400.0)), axis=-1).astype(np.float32)


def opening_features(values, graph, ticks):
    return np.concatenate((values, graph @ values, values * np.exp(-ticks[:, None, None] / 256.0)), axis=-1).astype(np.float32)
