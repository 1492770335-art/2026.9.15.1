"""Stream the fitted event encoder (both 10-lag and 15-lag 128-event memory) and construct readout features."""
import numpy as np

EVENT_LAGS = np.array([48, 32, 20, 12, 8, 5, 3, 2, 1, 0])
LONG_EVENT_LAGS = np.array([128, 96, 64, 48, 32, 24, 16, 12, 8, 6, 4, 3, 2, 1, 0])
FIELDS = [0, 5, 7, 10, 11, 12, 13, 14, 16, 18, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 34, 36, 37, 38, 39, 40, 41, 42, 43, 46, 48, 50, 51, 52, 53, 54, 55, 56, 57, 60, 64, 68, 72, 74, 75, 76, 77, 78, 79, 80, 81, 82]
QUOTE = [0, 20, 23, 26, 38, 39, 41, 42]
LAGS = np.array([1, 5, 15, 20, 40, 55, 60])
HORIZONS = np.array([5, 20, 60])
SCALE = np.array([.559, .272, .161])
RING_LEN = 129


class BookState:
    def __init__(self):
        self.tick = -1
        self.last = None
        self.stock = np.arange(50)
        self.count = np.zeros(50, int)
        self.total = np.zeros((241, 50))
        self.squares = np.zeros((97, 50))
        self.frames = np.zeros((RING_LEN, 50, 109), np.float16)
        self.times = np.zeros((RING_LEN, 50), int)
        self.prices = np.zeros((RING_LEN, 50), np.float32)
        self.market = np.zeros((RING_LEN, 50), np.float32)
        self.issued = np.zeros((61, 50, 3), np.float32)

    def _gather_lags(self, lags, t, price):
        slots = (self.count[:, None] - lags).clip(0) % RING_LEN
        stocks = self.stock[:, None]
        elapsed = (t - self.times[slots, stocks]).astype(np.float32)
        own = price[:, None] - self.prices[slots, stocks]
        drift = price.mean() - self.market[slots, stocks]
        context = np.stack((
            np.log1p(elapsed) / 4,
            np.arcsinh(own),
            np.arcsinh(drift),
            np.arcsinh((drift - own) / np.sqrt(1 + elapsed)),
        ), axis=2)
        return np.concatenate((self.frames[slots, stocks], context), axis=-1)

    def observe(self, x):
        x = x.astype(np.float16)
        self.tick += 1
        t = self.tick
        n = t + 1
        r = x[:, 0].astype(float) - .00136
        self.total[n % 241] = self.total[t % 241] + r
        self.squares[n % 97] = self.squares[t % 97] + r * r

        def move(h):
            return self.total[n % 241] - self.total[max(0, n - h) % 241]

        vol = np.sqrt((5 + self.squares[n % 97] - self.squares[max(0, n - 96) % 97]) / (min(n, 96) + 5)).clip(.35, 4)
        spans = []
        for h in (5, 20, 60, 240):
            m = move(h) / np.sqrt(h)
            spans.extend((np.arcsinh(m / vol), np.arcsinh(m.mean() - m)))
        frame = np.concatenate((
            np.arcsinh(x[:, :83].astype(np.float32)),
            x[:, 83:].astype(np.float32) - 1,
            np.stack([*spans, np.log(vol)], axis=1),
        ), axis=1).astype(np.float16)
        quote = x[:, QUOTE]
        change = np.ones(50, bool) if self.last is None else (quote != self.last).any(1)
        if t:
            self.count += change
        self.last = quote.copy()
        stocks = self.stock[change]
        slot = self.count[change] % RING_LEN
        price = self.total[n % 241].astype(np.float32)
        self.frames[slot, stocks] = frame[stocks]
        self.times[slot, stocks] = t
        self.prices[slot, stocks] = price[stocks]
        self.market[slot, stocks] = price.mean()
        self._last_price = price
        events = self._gather_lags(EVENT_LAGS, t, price)
        return frame.astype(np.float32), events, vol.astype(np.float32).clip(.5, 3)

    def long_events(self):
        return self._gather_lags(LONG_EVENT_LAGS, self.tick, self._last_price)

    def phase_inputs(self, raw):
        n = self.tick + 1
        if self.tick == 0:
            self.phase_sums = np.zeros((121, 50, len(FIELDS)), np.float64)
        x = raw.astype(np.float16).astype(np.float32)
        z = np.arcsinh(x[:, FIELDS])
        self.phase_sums[n % 121] = self.phase_sums[(n - 1) % 121] + z
        parts = [np.arcsinh(x[:, :83]), x[:, 83:] - 1]
        for h in (5, 24, 120):
            avg = (self.phase_sums[n % 121] - self.phase_sums[max(n - h, 0) % 121]) / min(n, h)
            parts.append((z - avg).astype(np.float32))
        squared = self.squares[n % 97] - self.squares[max(0, n - 96) % 97]
        vol = np.sqrt((8 + squared) / (min(n, 96) + 8)).clip(.45, 4)
        tail = [np.log(vol)]
        for h in (5, 20, 60, 240):
            r = (self.total[n % 241] - self.total[max(n - h, 0) % 241]) / np.sqrt(h)
            tail.extend((np.arcsinh(r), np.arcsinh((r - r.mean()) / vol)))
        tail.append(np.full(50, np.exp(-self.tick / 300)))
        parts.append(np.stack(tail, axis=1).astype(np.float32))
        return np.concatenate(parts, axis=1).clip(-10, 10).astype(np.float16).astype(np.float32), vol.astype(np.float32)

    def readout(self, p, x, graph):
        t = self.tick
        self.issued[t % 61] = p
        history = self.issued[np.maximum(t - LAGS, 0) % 61]
        move = self.total[(t + 1) % 241] - self.total[(np.maximum(t - LAGS, 0) + 1) % 241]
        return design(p[None], history[None], move[None], np.array([t]), x[None], graph)


def design(p, history, move, ticks, raw, graph):
    components = [p, np.tanh(.65 * np.arcsinh(raw.astype(np.float16).astype(np.float32)))]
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
    return np.concatenate((delta, graph @ delta, delta * np.exp(-ticks[:, None, None] / 400)), axis=-1).astype(np.float32)


def opening_features(values, graph, ticks):
    return np.concatenate((values, graph @ values, values * np.exp(-ticks[:, None, None] / 256)), axis=-1).astype(np.float32)
