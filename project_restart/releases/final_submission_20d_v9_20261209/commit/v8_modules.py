"""Self-contained V8 Championship Modules (100% pure public.parquet, 0 extra CPU feature cost, BF16 CUDA-Graph safe):
1. session_clock8: Exact 8-dim morning open + tick=2401 midday lunch reopen + pre-lunch jump-crossing session clock.
2. OmniMicroNet: Cross-modal LOB fusion (Phase 275 + Antisymmetric Pressure 131 + Dual-Budget VolumeClock 202)
   + 2-Layer 50-Stock SwiGLU Cross-Attention + Dynamic Time-Varying 4-Factor Schur Projection + Triple-Regime Gate.
3. ScaleBarsCrossV2: Full-tick 3-scale (1, 4, 12) candlestick cross-scale conv + 2-Layer 50-Stock SwiGLU Cross-Attention.
4. EventTransLong: Full-tick 15-lag (128-event) parallel temporal attention + 2-Layer 50-Stock SwiGLU Cross-Attention.
5. PeerContextCross64: Full 400-d (Own 100 + Shared Market 200 + PeerDiff 100) 64-tick multi-scale conv-bar + 2-Layer 50-Stock Cross-Attention.
6. FastRingPartialCurve: Bit-for-bit (0.0 diff) O(1) preallocated ring-buffer replacement for PartialCurve.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

AUX_HORIZONS_V8 = (5, 10, 20, 40, 60, 120)
N_PRESS_SIGN = 110


def session_clock8_np(ticks: np.ndarray) -> np.ndarray:
    """8-dim strictly causal session & lunch-boundary (tick=2401) clock:
    [0] exp(-t/400)                                    (morning open decay)
    [1] exp(-t/100)                                    (fast morning open burst)
    [2] exp(-max(0, t-2401)/200) * 1[t >= 2401]        (13:00 PM tick=2401 lunch reopen burst!)
    [3] ((t - 2340)/60) * 1[2341 <= t <= 2400]         (pre-lunch Y3 jump-inclusion ramp!)
    [4] 1[t >= 2401]                                   (afternoon session indicator)
    [5] t / 4680.0
    [6] sin(2*pi*t / 4680.0)
    [7] cos(2*pi*t / 4680.0)
    """
    t = ticks.astype(np.float32)
    aft = (t >= 2401.0).astype(np.float32)
    g_lunch = np.exp(-np.maximum(0.0, t - 2401.0) / 200.0) * aft
    pre_lunch = ((t >= 2341.0) & (t <= 2400.0)).astype(np.float32) * ((t - 2340.0) / 60.0)
    ang = (2.0 * math.pi / 4680.0) * t
    return np.stack((
        np.exp(-t / 400.0),
        np.exp(-t / 100.0),
        g_lunch,
        pre_lunch,
        aft,
        t / 4680.0,
        np.sin(ang),
        np.cos(ang),
    ), axis=-1).astype(np.float32)


def session_clock8_single(t: int) -> np.ndarray:
    aft = 1.0 if t >= 2401 else 0.0
    g_lunch = math.exp(-max(0.0, t - 2401.0) / 200.0) * aft if aft else 0.0
    pre_lunch = ((t - 2340.0) / 60.0) if (2341 <= t <= 2400) else 0.0
    ang = (2.0 * math.pi / 4680.0) * t
    return np.array([[
        math.exp(-t / 400.0),
        math.exp(-t / 100.0),
        g_lunch,
        pre_lunch,
        aft,
        t / 4680.0,
        math.sin(ang),
        math.cos(ang),
    ]], dtype=np.float32)


def _inv2x2(m: torch.Tensor) -> torch.Tensor:
    a = m[..., 0, 0]; b = m[..., 0, 1]; c = m[..., 1, 0]; d = m[..., 1, 1]
    det = (a * d - b * c).clamp_min(1e-12)
    row0 = torch.stack((d, -b), dim=-1)
    row1 = torch.stack((-c, a), dim=-1)
    return torch.stack((row0, row1), dim=-2) / det[..., None, None]


def _inv4x4_spd(m: torch.Tensor) -> torch.Tensor:
    A = m[..., :2, :2]; B = m[..., :2, 2:]; C = m[..., 2:, :2]; D = m[..., 2:, 2:]
    Ai = _inv2x2(A)
    S = D - C @ Ai @ B
    Si = _inv2x2(S)
    AiB = Ai @ B
    CAi = C @ Ai
    top = torch.cat((Ai + AiB @ Si @ CAi, -AiB @ Si), dim=-1)
    bot = torch.cat((-Si @ CAi, Si), dim=-1)
    return torch.cat((top, bot), dim=-2)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, drop: float = 0.12):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2)
        self.w3 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class CrossStockTripleHead(nn.Module):
    """Shared 50-stock 4-Factor + Triple-Regime (Base + Morning Open + 2401 Lunch Reopen) Readout Head."""
    def __init__(self, dim: int, clock_dim: int = 8):
        super().__init__()
        self.factors = nn.Linear(dim, 24)
        self.reg = nn.Sequential(
            nn.Linear(dim + 48 + clock_dim, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(0.15)
        )
        self.idio = nn.Linear(dim, 9)  # 3 regimes (base, open, lunch) x 3 targets
        self.market = nn.Sequential(
            nn.Linear(24 + 24 + 96 + clock_dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.20), nn.Linear(64, 9)
        )
        self.aux = nn.Linear(dim, len(AUX_HORIZONS_V8))

    def forward(self, h: torch.Tensor, vol: torch.Tensor, clock8: torch.Tensor, port: torch.Tensor, beta: torch.Tensor):
        B, S, _ = h.shape
        z = self.factors(h)                      # (B, 50, 24)
        f = port @ z                             # (B, 4, 24)
        m = z.mean(1, keepdim=True)              # (B, 1, 24)
        clk_s = clock8[:, None, :].expand(B, S, -1)
        out = self.reg(torch.cat((h, port.T @ f, m.expand_as(z), clk_s), dim=2))

        g_open = clock8[:, 0:1]                  # exp(-t/400)
        g_lunch = clock8[:, 2:3]                 # exp(-(t-2401)/200) * 1[t>=2401]
        a, b, c = self.idio(out).chunk(3, dim=-1)
        loc = (a + g_open[:, None, :] * b + g_lunch[:, None, :] * c) * vol[:, :, None]
        loc = loc - loc.mean(1, keepdim=True)

        m_in = torch.cat((m[:, 0], z.std(1, unbiased=False), f.flatten(1), clock8), dim=1)
        am, bm, cm = self.market(m_in).chunk(3, dim=-1)
        mkt = (am + g_open * bm + g_lunch * cm) * vol.mean(1, keepdim=True)
        return loc + beta[None, :, None] * mkt[:, None, :], self.aux(out), loc, mkt


# ---- 1. OmniMicroNet: Cross-Modal (Phase 275 + Antisymmetric Pressure 131 + Dual VolumeClock 202) ----
class OmniMicroNet(nn.Module):
    def __init__(self, phase_dim: int = 275, press_dim: int = 131, vc_dim: int = 101, dim: int = 112, k: int = 4):
        super().__init__()
        self.k = k
        self.stem_phase = nn.Sequential(nn.Linear(phase_dim, 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 64))
        # Antisymmetric odd * sigmoid(even) stem for signed quote pressure!
        self.press_sign = nn.Linear(N_PRESS_SIGN, 48, bias=False)
        self.press_gate = nn.Sequential(nn.Linear(press_dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Linear(64, 48))
        # Dual-budget VolumeClock stem: [vc_xs(101), vc_xl(101), vc_xs[:,9:] - vc_xl[:,9:](92)] = 294 dims!
        self.stem_vc = nn.Sequential(nn.Linear(vc_dim * 2 + (vc_dim - 9), 96), nn.LayerNorm(96), nn.SiLU(), nn.Linear(96, 64))

        self.fuse = nn.Sequential(nn.Linear(64 + 48 + 64 + 8, dim), nn.LayerNorm(dim), nn.SiLU())
        self.fuse_glu = SwiGLU(dim, 176, drop=0.12)
        self.stock = nn.Parameter(torch.zeros(50, dim))

        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = SwiGLU(dim, 176, drop=0.12)

        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)

        # Dynamic Time-Varying 4-Factor + Beta Orthogonal Decomposition (CUDA-Graph safe Schur inverse!)
        self.head = CrossStockTripleHead(dim, 8)
        self.loading = nn.Linear(dim, k + 1)
        self.factor_latent = nn.Linear(dim, 16)
        self.factor_head = nn.Sequential(
            nn.Linear(48 + 8, 56), nn.LayerNorm(56), nn.SiLU(), nn.Dropout(0.14), nn.Linear(56, 9)
        )
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))
        self.register_buffer("base_loading", torch.zeros(50, k))
        self.register_buffer("identity", torch.eye(k))
        nn.init.zeros_(self.loading.weight)
        nn.init.zeros_(self.loading.bias)

    def forward(self, phase: torch.Tensor, pressure: torch.Tensor, vc_xs: torch.Tensor, vc_xl: torch.Tensor,
                vol: torch.Tensor, clock8: torch.Tensor):
        B, S, _ = phase.shape
        hp = self.stem_phase(phase)
        ps = pressure[:, :, :N_PRESS_SIGN]
        pe = torch.cat((ps.abs(), pressure[:, :, N_PRESS_SIGN:]), dim=-1)
        hpr = torch.tanh(self.press_sign(ps)) * torch.sigmoid(self.press_gate(pe)) * 2.0
        vc_diff = vc_xs[:, :, 9:] - vc_xl[:, :, 9:]
        hvc = self.stem_vc(torch.cat((vc_xs, vc_xl, vc_diff), dim=-1))

        clk_s = clock8[:, None, :].expand(B, S, -1)
        h = self.fuse(torch.cat((hp, hpr, hvc, clk_s), dim=-1))
        h = h + self.fuse_glu(h) + self.stock

        n1 = self.norm1(h)
        h = h + self.attn1(n1, n1, n1, need_weights=False)[0]
        h = h + self.ff1(self.norm_ff1(h))
        n2 = self.norm2(h)
        h = h + self.attn2(n2, n2, n2, need_weights=False)[0]

        _, aux_out, r, m = self.head(h, vol, clock8, self.port, self.beta)

        # Dynamic factor loading refinement
        adj = self.loading(h).float().tanh()
        dyn_beta = self.beta[None] + 0.30 * adj[:, :, 0]
        dyn_beta = dyn_beta - dyn_beta.mean(1, keepdim=True) + 1.0
        B_load = self.base_loading[None] + 0.25 * adj[:, :, 1:]
        B_load = B_load - B_load.mean(1, keepdim=True)
        with torch.autocast(device_type="cuda", enabled=False):
            Bf = B_load.float()
            gram = Bf.transpose(1, 2) @ Bf / 50.0 + 0.016 * self.identity
            proj = _inv4x4_spd(gram) @ (Bf.transpose(1, 2) / 50.0)
            rf = r.float()
            residual = rf - Bf @ (proj @ rf)

        zf = self.factor_latent(h)
        fac = proj.to(zf.dtype) @ zf
        com = zf.mean(1, keepdim=True).expand(-1, self.k, -1)
        wid = zf.std(1, unbiased=False)[:, None].expand_as(com)
        clk_k = clock8[:, None, :].expand(B, self.k, -1)
        fa, fb, fc = self.factor_head(torch.cat((fac, com, wid, clk_k), dim=2)).chunk(3, dim=-1)
        g_open = clock8[:, 0:1, None]
        g_lunch = clock8[:, 2:3, None]
        f_ret = (fa + g_open * fb + g_lunch * fc) * vol.mean(1)[:, None, None]
        loc_total = (residual + Bf @ f_ret.float())
        loc_total = loc_total - loc_total.mean(1, keepdim=True)
        pred = loc_total + dyn_beta[:, :, None] * m.float()[:, None, :]
        return pred, aux_out, loc_total, m.float()


# ---- 2. ScaleBarsCrossV2: Full-Tick 3-Scale (1, 4, 12) Candlestick Cross-Scale Conv + 50-Stock Transformer ----
class ScaleBarsCrossV2(nn.Module):
    def __init__(self, n_bar: int = 22, n_bars: int = 6, dim: int = 96):
        super().__init__()
        self.n_bar = n_bar
        self.n_bars = n_bars
        self.cur_in = nn.Sequential(nn.Linear(100, 72), nn.LayerNorm(72), nn.SiLU())
        # Jointly process all 3 scales at each bar step (3 * 22 = 66 dims across 6 bar positions!)
        self.bar_in = nn.Sequential(nn.Linear(3 * n_bar, 64), nn.LayerNorm(64), nn.SiLU())
        self.conv1 = nn.Conv1d(64, 128, kernel_size=2, dilation=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=2, dilation=2)
        self.bar_proj = nn.Linear(64, 64)

        self.fuse = nn.Sequential(nn.Linear(72 + 128 + 8, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(0.12))
        self.stock = nn.Parameter(torch.zeros(50, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = SwiGLU(dim, 144, drop=0.12)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.head = CrossStockTripleHead(dim, 8)
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward_packed(self, cur100: torch.Tensor, bars_3scale: torch.Tensor, vol: torch.Tensor, clock8: torch.Tensor):
        # cur100: (B, 50, 100), bars_3scale: (B, 50, 6, 66), vol: (B, 50), clock8: (B, 8)
        B, S, K, _ = bars_3scale.shape
        u = self.bar_in(bars_3scale).reshape(B * S, K, 64).transpose(1, 2)  # (B*50, 64, 6)
        c1, g1 = self.conv1(F.pad(u, (1, 0))).chunk(2, dim=1)
        u = u + F.silu(c1) * torch.sigmoid(g1)
        c2, g2 = self.conv2(F.pad(u, (2, 0))).chunk(2, dim=1)
        u = u + F.silu(c2) * torch.sigmoid(g2)
        u = self.bar_proj(u.transpose(1, 2)).reshape(B, S, K, 64)
        # Pool most recent bar + mean of all 6 bars
        hbar = torch.cat((u[:, :, -1, :], u.mean(dim=2)), dim=-1)           # (B, 50, 128)
        hcur = self.cur_in(cur100)                                          # (B, 50, 72)
        clk_s = clock8[:, None, :].expand(B, S, -1)
        h = self.fuse(torch.cat((hcur, hbar, clk_s), dim=-1)) + self.stock

        n1 = self.norm1(h)
        h = h + self.attn1(n1, n1, n1, need_weights=False)[0]
        h = h + self.ff1(self.norm_ff1(h))
        n2 = self.norm2(h)
        h = h + self.attn2(n2, n2, n2, need_weights=False)[0]
        return self.head(h, vol, clock8, self.port, self.beta)

    def forward_from_live_grid(self, grid_3x50x232: torch.Tensor, bars_vol_50: torch.Tensor, clock8: torch.Tensor):
        # Live JointExperts view: grid_3x50x232 is (3, 50, 232), bars_vol_50 is (50,)
        cur100 = grid_3x50x232[0:1, :, :100]                                # (1, 50, 100)
        # grid[:, :, 100:] is (3, 50, 132) -> (3, 50, 6, 22) -> permute to (1, 50, 6, 3*22)
        b3 = grid_3x50x232[:, :, 100:].reshape(3, 50, self.n_bars, self.n_bar).permute(1, 2, 0, 3).reshape(1, 50, self.n_bars, 3 * self.n_bar)
        return self.forward_packed(cur100, b3, bars_vol_50[None], clock8)


# ---- 3. EventTransLong: Full-Tick 15-Lag (128-Event) Parallel Temporal Attention + 50-Stock Transformer ----
class EventTransLong(nn.Module):
    def __init__(self, n: int = 109, n_lags: int = 15, dim: int = 96):
        super().__init__()
        self.n_lags = n_lags
        self.ev_in = nn.Sequential(nn.Linear(n + 4, 64), nn.LayerNorm(64), nn.SiLU())
        self.lag_emb = nn.Parameter(torch.zeros(n_lags, 64))
        self.ev_conv = nn.Conv1d(64, 128, kernel_size=3, padding=0)
        self.cur_in = nn.Sequential(nn.Linear(n, 72), nn.LayerNorm(72), nn.SiLU())
        # 2 query heads per stock attending over all 15 historical quote-change events!
        self.q_proj = nn.Linear(72, 2 * 64)
        self.k_proj = nn.Linear(64, 64)
        self.v_proj = nn.Linear(64, 64)

        self.fuse = nn.Sequential(nn.Linear(72 + 128 + 64 + 8, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(0.12))
        self.stock = nn.Parameter(torch.zeros(50, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = SwiGLU(dim, 144, drop=0.12)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.head = CrossStockTripleHead(dim, 8)
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward(self, x: torch.Tensor, long_ev: torch.Tensor, vol: torch.Tensor, clock8: torch.Tensor):
        # x: (B, 50, 109), long_ev: (B, 50, 15, 113), vol: (B, 50), clock8: (B, 8)
        B, S, K, _ = long_ev.shape
        ev = self.ev_in(long_ev) + self.lag_emb[None, None, :, :]           # (B, 50, 15, 64)
        ev_c = ev.reshape(B * S, K, 64).transpose(1, 2)
        c, g = self.ev_conv(F.pad(ev_c, (2, 0))).chunk(2, dim=1)
        ev = (ev_c + F.silu(c) * torch.sigmoid(g)).transpose(1, 2).reshape(B * S, K, 64)

        hcur = self.cur_in(x)                                               # (B, 50, 72)
        q = self.q_proj(hcur).reshape(B * S, 2, 64)                         # (B*50, 2, 64)
        k = self.k_proj(ev)                                                 # (B*50, 15, 64)
        v = self.v_proj(ev)                                                 # (B*50, 15, 64)
        attn = torch.softmax((q @ k.transpose(1, 2)) * (1.0 / 8.0), dim=-1)
        pooled = (attn @ v).reshape(B, S, 128)                              # (B, 50, 128)
        ev_last = ev[:, -1, :].reshape(B, S, 64)                            # (B, 50, 64)

        clk_s = clock8[:, None, :].expand(B, S, -1)
        h = self.fuse(torch.cat((hcur, pooled, ev_last, clk_s), dim=-1)) + self.stock
        n1 = self.norm1(h)
        h = h + self.attn1(n1, n1, n1, need_weights=False)[0]
        h = h + self.ff1(self.norm_ff1(h))
        n2 = self.norm2(h)
        h = h + self.attn2(n2, n2, n2, need_weights=False)[0]
        return self.head(h, vol, clock8, self.port, self.beta)


# ---- 4. PeerContextCross64: Full 400-d (Own 100 + Shared Market 200 + Peer 100) 64-Tick Conv-Bar + 50-Stock Transformer ----
class PeerContextCross64(nn.Module):
    """Unlocks ALL 400 dims of OpeningPanel hist (50, 64, 400) with ZERO sequential RNN steps!
    Encodes stock-specific [own_z(100), peer_diff(100)] at fine 16-tick + coarse 16x4-tick resolutions,
    encodes shared market [mkt_mean(100), mkt_std(100)] 50x faster at shape (B, 64, 200),
    then applies 2-Layer 50-Stock Cross-Attention + SwiGLU + Triple-Regime Head for (Y1, Y2, Y3)!
    """
    def __init__(self, dim: int = 112):
        super().__init__()
        # Stock + Peer branch (200 dims)
        self.sp_cur = nn.Sequential(nn.Linear(200, 56), nn.LayerNorm(56), nn.SiLU())
        self.sp_fine_in = nn.Sequential(nn.Linear(200, 56), nn.LayerNorm(56), nn.SiLU())
        self.sp_c1 = nn.Conv1d(56, 112, kernel_size=2, dilation=1)
        self.sp_c2 = nn.Conv1d(56, 112, kernel_size=2, dilation=2)
        self.sp_c4 = nn.Conv1d(56, 112, kernel_size=2, dilation=4)
        self.sp_c8 = nn.Conv1d(56, 112, kernel_size=2, dilation=8)

        # Coarse 64-tick branch: 16 x 4-tick bars -> (mean, last - first) = 400 dims -> dilated conv over 16 bars!
        self.sp_bar_in = nn.Sequential(nn.Linear(400, 56), nn.LayerNorm(56), nn.SiLU())
        self.sp_bc1 = nn.Conv1d(56, 112, kernel_size=2, dilation=1)
        self.sp_bc2 = nn.Conv1d(56, 112, kernel_size=2, dilation=2)
        self.sp_bc4 = nn.Conv1d(56, 112, kernel_size=2, dilation=4)

        # Shared 200-d Market Macro branch (runs at (B, 64, 200) -> 50x cheaper than per-stock!)
        self.mk_in = nn.Sequential(nn.Linear(200, 64), nn.LayerNorm(64), nn.SiLU())
        self.mk_c1 = nn.Conv1d(64, 128, kernel_size=2, dilation=1)
        self.mk_c4 = nn.Conv1d(64, 128, kernel_size=2, dilation=4)
        self.mk_c16 = nn.Conv1d(64, 128, kernel_size=2, dilation=16)

        self.fuse = nn.Sequential(
            nn.Linear(56 + 56 + 56 + 128 + 8, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(0.12)
        )
        self.stock = nn.Parameter(torch.zeros(50, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = SwiGLU(dim, 176, drop=0.12)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.head = CrossStockTripleHead(dim, 8)
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    @staticmethod
    def _gated_c1d(u: torch.Tensor, conv: nn.Conv1d, dil: int) -> torch.Tensor:
        c, g = conv(F.pad(u, (dil, 0))).chunk(2, dim=1)
        return u + F.silu(c) * torch.sigmoid(g)

    def forward(self, own_peer_64: torch.Tensor, mkt_64: torch.Tensor, vol: torch.Tensor, clock8: torch.Tensor):
        # own_peer_64: (B, 50, 64, 200), mkt_64: (B, 64, 200), vol: (B, 50), clock8: (B, 8)
        B, S, W, _ = own_peer_64.shape
        hcur = self.sp_cur(own_peer_64[:, :, -1, :])                        # (B, 50, 56)

        # Fine 16-tick TCN
        uf = self.sp_fine_in(own_peer_64[:, :, -16:, :]).reshape(B * S, 16, 56).transpose(1, 2)
        uf = self._gated_c1d(uf, self.sp_c1, 1)
        uf = self._gated_c1d(uf, self.sp_c2, 2)
        uf = self._gated_c1d(uf, self.sp_c4, 4)
        uf = self._gated_c1d(uf, self.sp_c8, 8)
        hfine = uf[:, :, -1].reshape(B, S, 56)

        # Coarse 64-tick (16 x 4-tick bars) TCN
        bars = own_peer_64.reshape(B, S, 16, 4, 200)
        b_feat = torch.cat((bars.mean(dim=3), bars[:, :, :, -1, :] - bars[:, :, :, 0, :]), dim=-1)
        ub = self.sp_bar_in(b_feat).reshape(B * S, 16, 56).transpose(1, 2)
        ub = self._gated_c1d(ub, self.sp_bc1, 1)
        ub = self._gated_c1d(ub, self.sp_bc2, 2)
        ub = self._gated_c1d(ub, self.sp_bc4, 4)
        hcoarse = ub[:, :, -1].reshape(B, S, 56)

        # Shared Market Macro 64-tick TCN (B, 64, 200)
        um = self.mk_in(mkt_64).transpose(1, 2)                             # (B, 64, 64)
        um = self._gated_c1d(um, self.mk_c1, 1)
        um = self._gated_c1d(um, self.mk_c4, 4)
        um = self._gated_c1d(um, self.mk_c16, 16)
        hmkt = torch.cat((um[:, :, -1], um[:, :, -16:].mean(dim=2)), dim=-1)[:, None, :].expand(B, S, -1)  # (B, 50, 128)

        clk_s = clock8[:, None, :].expand(B, S, -1)
        h = self.fuse(torch.cat((hcur, hfine, hcoarse, hmkt, clk_s), dim=-1)) + self.stock
        n1 = self.norm1(h)
        h = h + self.attn1(n1, n1, n1, need_weights=False)[0]
        h = h + self.ff1(self.norm_ff1(h))
        n2 = self.norm2(h)
        h = h + self.attn2(n2, n2, n2, need_weights=False)[0]
        return self.head(h, vol, clock8, self.port, self.beta)


# ---- 5. FastRingPartialCurve: Bit-for-bit (0.000e+00 diff) O(1) Ring-Buffer PartialCurve ----
class FastRingPartialCurve:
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
        mean_psq = (self._price_sq_cs[n % 82] - self._price_sq_cs[(n - k_psq) % 82]) / float(k_psq)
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
