"""Championship 100%-pure-competition-data expert modules (shared between training and deployment).
Zero external data, zero lightgbm dependency, strictly causal online streaming.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


def _inv2x2(m):
    a = m[..., 0, 0]; b = m[..., 0, 1]; c = m[..., 1, 0]; d = m[..., 1, 1]
    det = (a * d - b * c).clamp_min(1e-12)
    row0 = torch.stack((d, -b), dim=-1)
    row1 = torch.stack((-c, a), dim=-1)
    return torch.stack((row0, row1), dim=-2) / det[..., None, None]


def _inv4x4_spd(m):
    """Exact CUDA-Graph-safe 4x4 SPD inverse via 2x2 Schur complement (zero cuSOLVER calls)."""
    A = m[..., :2, :2]; B = m[..., :2, 2:]; C = m[..., 2:, :2]; D = m[..., 2:, 2:]
    Ai = _inv2x2(A)
    S = D - C @ Ai @ B
    Si = _inv2x2(S)
    AiB = Ai @ B
    CAi = C @ Ai
    top_left = Ai + AiB @ Si @ CAi
    top_right = -AiB @ Si
    bot_left = -Si @ CAi
    bot_right = Si
    top = torch.cat((top_left, top_right), dim=-1)
    bot = torch.cat((bot_left, bot_right), dim=-1)
    return torch.cat((top, bot), dim=-2)


# ---- 1. FactorNet (dynamic time-varying factor loadings B_t and market beta_t) ----
# Reuses exact 275-d BookState.phase_inputs(raw) + phase_vol + gate!
class FactorNet(nn.Module):
    def __init__(self, n: int = 275, k: int = 4):
        super().__init__()
        self.k = k
        self.current = nn.Sequential(
            nn.Linear(n, 144), nn.LayerNorm(144), nn.SiLU(), nn.Dropout(0.12), nn.Linear(144, 96)
        )
        self.stock = nn.Parameter(torch.zeros(50, 96))
        self.norm = nn.LayerNorm(96)
        self.attn = nn.MultiheadAttention(96, 4, dropout=0.1, batch_first=True)
        self.factors = nn.Linear(96, 24)
        self.reg = nn.Sequential(nn.Linear(144, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.15))
        self.idio = nn.Linear(96, 6)
        self.market = nn.Sequential(
            nn.Linear(144, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 6)
        )
        self.aux = nn.Identity()
        self.loading = nn.Linear(96, k + 1)
        self.factor_latent = nn.Linear(96, 16)
        self.factor_head = nn.Sequential(
            nn.Linear(48, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(0.14), nn.Linear(48, 6)
        )
        self.future = nn.Linear(96, 66)
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))
        self.register_buffer("base_loading", torch.zeros(50, k))
        self.register_buffer("identity", torch.eye(k))
        nn.init.zeros_(self.loading.weight)
        nn.init.zeros_(self.loading.bias)

    def forward(self, x, v, gate):
        h = self.current(x) + self.stock
        n = self.norm(h)
        h = h + self.attn(n, n, n, need_weights=False)[0]
        z = self.factors(h)
        f0 = self.port @ z
        m0 = z.mean(1, keepdim=True)
        out = self.reg(torch.cat((h, self.port.T @ f0, m0.expand_as(z)), dim=2))
        a, b = self.idio(out).chunk(2, dim=-1)
        r = (a + gate[:, None, :] * b) * v[:, :, None]
        r = r - r.mean(1, keepdim=True)
        a, b = self.market(torch.cat((m0[:, 0], z.std(1, unbiased=False), f0.flatten(1)), dim=1)).chunk(2, dim=-1)
        m = (a + gate * b) * v.mean(1, keepdim=True)
        h_out = out
        adj = self.loading(h_out).float().tanh()
        beta = self.beta[None] + 0.35 * adj[:, :, 0]
        beta = beta - beta.mean(1, keepdim=True) + 1.0
        B = self.base_loading[None] + 0.28 * adj[:, :, 1:]
        B = B - B.mean(1, keepdim=True)
        with torch.autocast(device_type="cuda", enabled=False):
            B_f = B.float()
            gram = B_f.transpose(1, 2) @ B_f / 50.0 + 0.016 * self.identity
            proj = _inv4x4_spd(gram) @ (B_f.transpose(1, 2) / 50.0)
            r_f = r.float()
            residual = r_f - B_f @ (proj @ r_f)
        z_f = self.factor_latent(h_out)
        factor = proj.to(z_f.dtype) @ z_f
        common = z_f.mean(1, keepdim=True).expand(-1, self.k, -1)
        width = z_f.std(1, unbiased=False)[:, None].expand_as(common)
        fa, fb = self.factor_head(torch.cat((factor, common, width), dim=2)).chunk(2, dim=-1)
        f = (fa + fb * gate[:, None, :]) * v.mean(1)[:, None, None]
        p = residual + B_f @ f.float() + beta[:, :, None] * m.float()[:, None]
        return p, self.future(h_out), residual, m.float(), f.float(), proj, beta


# ---- 2. PairNet (antisymmetric 50x50 pairwise spread decoder) ----
# Reuses exact 275-d BookState.phase_inputs(raw) + phase_vol + gate!
class PairNet(nn.Module):
    def __init__(self, width: int = 275):
        super().__init__()
        self.state = nn.Sequential(
            nn.Linear(width, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.12), nn.Linear(128, 72)
        )
        self.identity = nn.Parameter(torch.zeros(50, 72))
        self.query = nn.Linear(72, 16)
        self.local = nn.Sequential(nn.Linear(88, 72), nn.LayerNorm(72), nn.SiLU(), nn.Dropout(0.14))
        self.potential = nn.Linear(72, 6)
        self.direction = nn.Linear(72, 16, bias=False)
        self.reliability = nn.Linear(72, 16)
        self.spread = nn.Linear(16, 3, bias=False)
        self.aux = nn.Linear(72, 66)

    def forward(self, x, vol, gate):
        h = self.state(x) + self.identity
        m = self.query(h).mean(1, keepdim=True).expand(-1, 50, -1)
        latent = self.local(torch.cat([h, m], dim=2))
        a, b = self.potential(latent).chunk(2, dim=-1)
        potential = (a + b * gate[:, None]) * vol[:, :, None]
        direction = self.direction(latent)
        confidence = self.reliability(latent)
        si = direction[:, :, None, :]
        sj = direction[:, None, :, :]
        u = confidence[:, :, None, :]
        v = confidence[:, None, :, :]
        mask = torch.sigmoid((u + v) * 0.5 - (u - v).abs() * 0.45)
        spread = self.spread(torch.tanh(si - sj) * mask)
        pair_vol = (vol[:, :, None] + vol[:, None, :]) * 0.5
        edges = potential[:, :, None] - potential[:, None] + spread * pair_vol[:, :, :, None]
        return edges.mean(2), edges, self.aux(latent)


# ---- 3. DensePathNet (64-tick time-reversal antisymmetric 9-window Y3 path encoder) ----
PATH_CONT_IDX = [0, 1, 2, 4, 7, 11, 12, 13, 14, 15, 17, 18, 21, 25, 26, 38, 41, 42, 50, 51, 54, 55, 66, 69, 74, 77, 78]
PATH_OFFSETS = np.arange(0, 41, 5)
PATH_PHI = np.stack([np.cos(np.pi * k * PATH_OFFSETS / 40.0) for k in range(3)], axis=0).astype(np.float32)  # (3, 9)


class PathEncoder(nn.Module):
    def __init__(self, n: int = 44):
        super().__init__()
        self.patch = nn.Sequential(nn.Linear(n, 28), nn.LayerNorm(28), nn.SiLU())
        self.path = nn.Sequential(nn.Linear(8 * 28, 48), nn.LayerNorm(48), nn.SiLU(), nn.Linear(48, 24), nn.SiLU())
        self.read = nn.Sequential(nn.Linear(48, 32), nn.SiLU(), nn.Linear(32, 3))

    def forward(self, x):
        # x: (B, 50, 8, 44)
        h = self.path(self.patch(x.float()).flatten(2))
        p = self.read(torch.cat((h, h.mean(1, keepdim=True).expand_as(h)), dim=2))
        return p - p.mean(1, keepdim=True)


class DensePathEnsemble(nn.Module):
    """Multi-seed time-reversal antisymmetric 64-tick Y3 path encoder."""
    def __init__(self, seeds: int = 3, dim: int = 44):
        super().__init__()
        self.nets = nn.ModuleList([PathEncoder(dim) for _ in range(seeds)])
        self.register_buffer("phi", torch.from_numpy(PATH_PHI))

    @staticmethod
    def _reverse(x):
        xr = x.flip(2).clone()
        xr[:, :, :, 0] = -xr[:, :, :, 0]
        return xr

    def forward(self, x):
        # x: (B, 50, 8, 44) -> returns (B, 50, 6) stock-relative Y3 horizon curve features
        xr = self._reverse(x)
        outs = []
        for net in self.nets:
            a = net(x) @ self.phi      # (B, 50, 9)
            b = net(xr) @ self.phi     # (B, 50, 9)
            odd = 0.5 * (a - b)
            curv = odd[:, :, 4:5] - 0.5 * (odd[:, :, 0:1] + odd[:, :, 8:9])
            outs.append(torch.cat((odd[:, :, ::4], curv, a[:, :, 4::4]), dim=2))
        return torch.stack(outs, dim=0).mean(0)


class DensePathState:
    """Strictly causal online 64-tick (8 x 8-tick) cumulative-sum ring buffer."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.tick = -1
        self.ring = np.zeros((65, 50, 44), dtype=np.float64)

    def observe(self, raw_f32: np.ndarray) -> np.ndarray:
        self.tick += 1
        t = self.tick
        n = t + 1
        x16 = raw_f32.astype(np.float16)
        c = np.tanh(0.65 * np.arcsinh(x16[:, PATH_CONT_IDX].astype(np.float32)))
        d = x16[:, 83:].astype(np.float32) - 1.0
        cur = np.concatenate((c, d), axis=1)
        self.ring[n % 65] = self.ring[t % 65] + cur
        # 8 patches of 8 ticks ending at n: [n-64..n-56], ..., [n-8..n]
        ends = np.maximum(0, n - 8 * np.arange(7, -1, -1))
        starts = np.maximum(0, ends - 8)
        counts = np.maximum(1, ends - starts)[:, None, None]
        diff = self.ring[ends % 65] - self.ring[starts % 65]
        # (8, 50, 44) -> (50, 8, 44)
        return (diff / counts).transpose(1, 0, 2).astype(np.float32)


def batch_dense_path_patches(raw: np.ndarray, t_idx: np.ndarray | None = None) -> np.ndarray:
    """Exact batch equivalent of DensePathState.observe for fast training/OOF."""
    x16 = raw.astype(np.float16)
    c = np.tanh(0.65 * np.arcsinh(x16[:, :, PATH_CONT_IDX].astype(np.float32)))
    d = x16[:, :, 83:].astype(np.float32) - 1.0
    x = np.concatenate((c, d), axis=2)
    s = np.concatenate((np.zeros_like(x[:1], dtype=np.float64), x.cumsum(0, dtype=np.float64)), axis=0)
    if t_idx is None:
        t_idx = np.arange(len(raw))
    end = t_idx[:, None] + 1 - 8 * np.arange(7, -1, -1)[None]
    start = np.maximum(0, end - 8)
    end = np.maximum(0, end)
    patches = (s[end] - s[start]) / np.maximum(1, end - start)[:, :, None, None]
    return patches.transpose(0, 2, 1, 3).astype(np.float32)


# ---- 5. EventNetAttn (wide 128-d event-clock GRU + 4-head 50-stock Cross-Stock Self-Attention) ----
# Reuses exact (frame, events, vol) already computed by BookState.observe(raw) -> ZERO extra CPU cost!
class EventNetAttn(nn.Module):
    def __init__(self, n: int = 109):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n + 4, 88), nn.LayerNorm(88), nn.SiLU())
        self.rnn = nn.GRU(88, 112, batch_first=True)
        self.current = nn.Sequential(nn.Linear(n, 96), nn.LayerNorm(96), nn.SiLU())
        self.proj_in = nn.Sequential(nn.Linear(208, 128), nn.LayerNorm(128), nn.SiLU())
        self.stock_emb = nn.Parameter(torch.zeros(50, 128))
        self.attn_norm = nn.LayerNorm(128)
        self.attn = nn.MultiheadAttention(128, 4, dropout=0.1, batch_first=True)
        self.message = nn.Linear(128, 32)
        self.head = nn.Sequential(
            nn.LayerNorm(192), nn.Linear(192, 128), nn.SiLU(), nn.Dropout(0.16), nn.Linear(128, 3)
        )
        self.common = nn.Sequential(
            nn.Linear(192, 80), nn.LayerNorm(80), nn.SiLU(), nn.Dropout(0.20), nn.Linear(80, 3)
        )
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward(self, x, events, vol):
        b, s, k, _ = events.shape
        encoded = self.encoder(events).reshape(b * s, k, -1)
        _, last = self.rnn(encoded)
        h0 = self.proj_in(torch.cat((self.current(x), last[0].reshape(b, s, -1)), dim=-1)) + self.stock_emb
        hn = self.attn_norm(h0)
        h = h0 + self.attn(hn, hn, hn, need_weights=False)[0]
        v = self.message(h)
        m = v.mean(1, keepdim=True)
        std_v = v.std(1, unbiased=False)
        factors = self.port @ v
        local = self.head(torch.cat((h, m.expand_as(v), self.port.T @ factors), dim=-1)) * vol[:, :, None]
        local = local - local.mean(1, keepdim=True)
        market = self.common(torch.cat((m[:, 0], std_v, factors.flatten(1)), dim=1)) * vol.mean(1, keepdim=True)
        return local + self.beta[None, :, None] * market[:, None, :], local, market


# ---- 6. PeerTCN32 (32-tick dilated CausalGatedBlock TCN on 400-d peer_history) ----
class PeerTCN32(nn.Module):
    def __init__(self):
        super().__init__()
        try:
            from .opening_blocks import CausalGatedBlock
        except ImportError:
            from opening_blocks import CausalGatedBlock
        self.head1 = nn.Linear(128, 1)
        self.head2 = nn.Linear(128, 1)
        self.input = nn.Linear(400, 128)
        with torch.no_grad():
            self.input.weight[:, 300:] = 0
        self.blocks = nn.ModuleList([CausalGatedBlock(d) for d in (1, 2, 4, 8, 16)])

    def forward(self, x):
        h = self.input(x)
        for blk in self.blocks:
            h = blk(h)
        last = h[:, -1]
        return torch.cat((self.head1(last), self.head2(last)), dim=-1)


# ---- 4. Online Multiscale Variance-Ratio Calibrator (causal 96/640-tick regime scaling) ----
class VarianceRatioState:
    """Strictly causal online equivalent of experiment_variance_ratio_calibration_v1.py."""
    def __init__(self):
        self.reset()

    def reset(self):
        self.tick = -1
        self.r_sum = np.zeros((13, 50), dtype=np.float64)
        self.r_sq_sum = np.zeros((641, 50), dtype=np.float64)
        self.r12_sq_sum = np.zeros((641, 50), dtype=np.float64)
        self.m_sum = np.zeros(13, dtype=np.float64)
        self.m_sq_sum = np.zeros(641, dtype=np.float64)
        self.m12_sq_sum = np.zeros(641, dtype=np.float64)

    def observe(self, raw_f32: np.ndarray):
        self.tick += 1
        t = self.tick
        n = t + 1
        r = raw_f32[:, 0].astype(np.float16).astype(np.float64) - 0.00136
        m = float(r.mean())
        self.r_sum[n % 13] = self.r_sum[t % 13] + r
        self.m_sum[n % 13] = self.m_sum[t % 13] + m
        r12 = (self.r_sum[n % 13] - self.r_sum[max(0, n - 12) % 13]) / np.sqrt(12.0)
        m12 = (self.m_sum[n % 13] - self.m_sum[max(0, n - 12) % 13]) / np.sqrt(12.0)
        self.r_sq_sum[n % 641] = self.r_sq_sum[t % 641] + r * r
        self.r12_sq_sum[n % 641] = self.r12_sq_sum[t % 641] + r12 * r12
        self.m_sq_sum[n % 641] = self.m_sq_sum[t % 641] + m * m
        self.m12_sq_sum[n % 641] = self.m12_sq_sum[t % 641] + m12 * m12

        stock_cols = []
        mkt_cols = []
        for w in (96, 640):
            length = float(min(n, w))
            idx_lo = max(0, n - w) % 641
            idx_hi = n % 641
            s_single = (8.0 + (self.r_sq_sum[idx_hi] - self.r_sq_sum[idx_lo])) / (8.0 + length)
            s_multi = (8.0 + (self.r12_sq_sum[idx_hi] - self.r12_sq_sum[idx_lo])) / (8.0 + length)
            stock_cols.append(np.clip(0.5 * np.log(np.clip(s_single, 0.025, 15.0)), -1.7, 1.6))
            stock_cols.append(np.clip(0.5 * np.log(s_multi / s_single), -1.35, 1.35))

            m_single = (8.0 + (self.m_sq_sum[idx_hi] - self.m_sq_sum[idx_lo])) / (8.0 + length)
            m_multi = (8.0 + (self.m12_sq_sum[idx_hi] - self.m12_sq_sum[idx_lo])) / (8.0 + length)
            mkt_cols.append(float(np.clip(0.5 * np.log(np.clip(m_single, 0.025, 15.0)), -1.7, 1.6)))
            mkt_cols.append(float(np.clip(0.5 * np.log(m_multi / m_single), -1.35, 1.35)))

        absolute = stock_cols[0]
        rel_vol = absolute - absolute.mean()
        op = float(np.exp(-t / 350.0))
        stock_cols.extend([rel_vol, op * rel_vol, op * stock_cols[1], stock_cols[1] * rel_vol])
        mkt_cols.extend([float(absolute.mean()), float(stock_cols[1].mean()), op, op * mkt_cols[1]])
        return stock_cols, mkt_cols

    @staticmethod
    def design_tick(pred_50x3: np.ndarray, stock_cols, mkt_cols):
        # Returns (50, 17, 3) or per-target (50, 17) features
        # 8 stock-relative + 9 market features (last = raw market m for market-to-relative amplitude calibration!)
        out = np.empty((3, 50, 17), dtype=np.float64)
        for j in range(3):
            v = pred_50x3[:, j].astype(np.float64)
            m = float(v.mean())
            a = v - m
            for idx, s in enumerate(stock_cols):
                x = a * s
                out[j, :, idx] = x - x.mean()
            for idx, ms in enumerate(mkt_cols):
                out[j, :, 8 + idx] = m * ms
            out[j, :, 16] = m
        return out
