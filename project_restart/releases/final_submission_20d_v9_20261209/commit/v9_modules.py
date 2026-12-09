"""Self-contained V9 Clean Breakthrough Modules (100% pure public.parquet, 0 extra CPU cost, BF16 CUDA-Graph safe):
Combines V8's two highest-signal representations (400-d Full Own+Market+Peer 64-tick panel & Full-Tick 3-Scale Candlesticks)
with V7's rock-solid anti-overfit architecture & training recipe (4-dim smooth intraday_clock + 2-way opening gate + 1/vol joint_v7_loss):
1. PeerConvCross400: Full 400-d (Own 100 + Shared Market 200 + PeerDiff 100) Multi-Scale Conv-Bar + 2-Layer 50-Stock SwiGLU Transformer.
2. PeerGRUCross400: Full 400-d Dual-Branch (Fine-16 + Coarse-16x4 GRU) + Shared Market 16x4 GRU + 2-Layer 50-Stock SwiGLU Transformer.
3. ScaleBarsCleanV2: Full-Tick 3-Scale (1, 4, 12) Candlestick Cross-Scale Conv + 2-Layer 50-Stock SwiGLU Transformer.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

AUX_HORIZONS_V9 = (5, 10, 20, 40, 60, 120)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, drop: float = 0.12):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2)
        self.w3 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class CleanV7StyleHead(nn.Module):
    """Exact proven V7 2-way (base + exp(-t/400) opening gate) + 4-dim smooth intraday_clock + 4-Factor bottleneck head!"""
    def __init__(self, dim: int, clock_dim: int = 4):
        super().__init__()
        self.factors = nn.Linear(dim, 24)
        self.reg = nn.Sequential(
            nn.Linear(dim + 48 + clock_dim, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.15)
        )
        self.idio = nn.Linear(96, 6)
        self.market = nn.Sequential(
            nn.Linear(24 + 24 + 96 + clock_dim, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.20), nn.Linear(64, 6)
        )
        self.aux = nn.Linear(96, len(AUX_HORIZONS_V9))

    def forward(self, h: torch.Tensor, vol: torch.Tensor, clock4: torch.Tensor, port: torch.Tensor, beta: torch.Tensor):
        B, S, _ = h.shape
        z = self.factors(h)
        f = port @ z
        m = z.mean(1, keepdim=True)
        clk_s = clock4[:, None, :].expand(B, S, -1)
        out = self.reg(torch.cat((h, port.T @ f, m.expand_as(z), clk_s), dim=2))

        gate = clock4[:, :1]  # smooth exp(-t/400) ONLY — zero step-function overfitting!
        a, b = self.idio(out).chunk(2, dim=-1)
        loc = (a + gate[:, None, :] * b) * vol[:, :, None]
        loc = loc - loc.mean(1, keepdim=True)

        m_in = torch.cat((m[:, 0], z.std(1, unbiased=False), f.flatten(1), clock4), dim=1)
        am, bm = self.market(m_in).chunk(2, dim=-1)
        mkt = (am + gate * bm) * vol.mean(1, keepdim=True)
        return loc + beta[None, :, None] * mkt[:, None, :], self.aux(out), loc, mkt


# ---- 1. PeerConvCross400: Clean V7-recipe 400-d Multi-Scale Conv-Bar + 2-Layer 50-Stock SwiGLU Transformer ----
class PeerConvCross400(nn.Module):
    def __init__(self, dim: int = 96):
        super().__init__()
        self.sp_cur = nn.Sequential(nn.Linear(200, 56), nn.LayerNorm(56), nn.SiLU())
        self.sp_fine_in = nn.Sequential(nn.Linear(200, 56), nn.LayerNorm(56), nn.SiLU())
        self.sp_c1 = nn.Conv1d(56, 112, kernel_size=2, dilation=1)
        self.sp_c2 = nn.Conv1d(56, 112, kernel_size=2, dilation=2)
        self.sp_c4 = nn.Conv1d(56, 112, kernel_size=2, dilation=4)
        self.sp_c8 = nn.Conv1d(56, 112, kernel_size=2, dilation=8)

        self.sp_bar_in = nn.Sequential(nn.Linear(400, 56), nn.LayerNorm(56), nn.SiLU())
        self.sp_bc1 = nn.Conv1d(56, 112, kernel_size=2, dilation=1)
        self.sp_bc2 = nn.Conv1d(56, 112, kernel_size=2, dilation=2)
        self.sp_bc4 = nn.Conv1d(56, 112, kernel_size=2, dilation=4)

        # Compact regularized 48-d shared market representation (prevents memorizing 16-day macro noise!)
        self.mk_in = nn.Sequential(nn.Linear(200, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(0.15))
        self.mk_c1 = nn.Conv1d(48, 96, kernel_size=2, dilation=1)
        self.mk_c4 = nn.Conv1d(48, 96, kernel_size=2, dilation=4)
        self.mk_c16 = nn.Conv1d(48, 96, kernel_size=2, dilation=16)

        self.fuse = nn.Sequential(
            nn.Linear(56 + 56 + 56 + 96, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(0.12)
        )
        self.stock = nn.Parameter(torch.zeros(50, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = SwiGLU(dim, 144, drop=0.12)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.head = CleanV7StyleHead(dim, 4)
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    @staticmethod
    def _gated_c1d(u: torch.Tensor, conv: nn.Conv1d, dil: int) -> torch.Tensor:
        c, g = conv(F.pad(u, (dil, 0))).chunk(2, dim=1)
        return u + F.silu(c) * torch.sigmoid(g)

    def forward(self, own_peer_64: torch.Tensor, mkt_64: torch.Tensor, vol: torch.Tensor, clock4: torch.Tensor):
        B, S, _, _ = own_peer_64.shape
        hcur = self.sp_cur(own_peer_64[:, :, -1, :])

        uf = self.sp_fine_in(own_peer_64[:, :, -16:, :]).reshape(B * S, 16, 56).transpose(1, 2)
        uf = self._gated_c1d(uf, self.sp_c1, 1)
        uf = self._gated_c1d(uf, self.sp_c2, 2)
        uf = self._gated_c1d(uf, self.sp_c4, 4)
        uf = self._gated_c1d(uf, self.sp_c8, 8)
        hfine = uf[:, :, -1].reshape(B, S, 56)

        bars = own_peer_64.reshape(B, S, 16, 4, 200)
        b_feat = torch.cat((bars.mean(dim=3), bars[:, :, :, -1, :] - bars[:, :, :, 0, :]), dim=-1)
        ub = self.sp_bar_in(b_feat).reshape(B * S, 16, 56).transpose(1, 2)
        ub = self._gated_c1d(ub, self.sp_bc1, 1)
        ub = self._gated_c1d(ub, self.sp_bc2, 2)
        ub = self._gated_c1d(ub, self.sp_bc4, 4)
        hcoarse = ub[:, :, -1].reshape(B, S, 56)

        um = self.mk_in(mkt_64).transpose(1, 2)
        um = self._gated_c1d(um, self.mk_c1, 1)
        um = self._gated_c1d(um, self.mk_c4, 4)
        um = self._gated_c1d(um, self.mk_c16, 16)
        hmkt = torch.cat((um[:, :, -1], um[:, :, -16:].mean(dim=2)), dim=-1)[:, None, :].expand(B, S, -1)

        h = self.fuse(torch.cat((hcur, hfine, hcoarse, hmkt), dim=-1)) + self.stock
        n1 = self.norm1(h)
        h = h + self.attn1(n1, n1, n1, need_weights=False)[0]
        h = h + self.ff1(self.norm_ff1(h))
        n2 = self.norm2(h)
        h = h + self.attn2(n2, n2, n2, need_weights=False)[0]
        return self.head(h, vol, clock4, self.port, self.beta)


# ---- 2. PeerGRUCross400: STCrossNet upgraded to full 400-d (Own+Peer Dual-GRU + Shared Market 16-bar GRU) ----
class PeerGRUCross400(nn.Module):
    def __init__(self, dim: int = 96):
        super().__init__()
        self.fine_in = nn.Sequential(nn.Linear(200, 64), nn.LayerNorm(64), nn.SiLU())
        self.fine_gru = nn.GRU(64, 64, batch_first=True)
        self.coarse_in = nn.Sequential(nn.Linear(400, 64), nn.LayerNorm(64), nn.SiLU())
        self.coarse_gru = nn.GRU(64, 64, batch_first=True)
        self.cur_in = nn.Sequential(nn.Linear(200, 64), nn.LayerNorm(64), nn.SiLU())

        # Shared 16x4-tick market bar GRU (runs on batch B, not B*50 -> ultra-fast!)
        self.mkt_in = nn.Sequential(nn.Linear(400, 48), nn.LayerNorm(48), nn.SiLU(), nn.Dropout(0.15))
        self.mkt_gru = nn.GRU(48, 48, batch_first=True)

        self.fuse = nn.Sequential(nn.Linear(192 + 48, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(0.12))
        self.stock = nn.Parameter(torch.zeros(50, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = SwiGLU(dim, 144, drop=0.12)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.head = CleanV7StyleHead(dim, 4)
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward(self, own_peer_64: torch.Tensor, mkt_64: torch.Tensor, vol: torch.Tensor, clock4: torch.Tensor):
        B, S, _, _ = own_peer_64.shape
        fine = self.fine_in(own_peer_64[:, :, -16:, :]).reshape(B * S, 16, 64)
        _, hf = self.fine_gru(fine)
        hf = hf[0].reshape(B, S, 64)

        bars = own_peer_64.reshape(B, S, 16, 4, 200)
        bar_feat = torch.cat((bars.mean(dim=3), bars[:, :, :, -1, :] - bars[:, :, :, 0, :]), dim=-1)
        coarse = self.coarse_in(bar_feat).reshape(B * S, 16, 64)
        _, hc = self.coarse_gru(coarse)
        hc = hc[0].reshape(B, S, 64)

        mbars = mkt_64.reshape(B, 16, 4, 200)
        mb_feat = torch.cat((mbars.mean(dim=2), mbars[:, :, -1, :] - mbars[:, :, 0, :]), dim=-1)
        _, hm = self.mkt_gru(self.mkt_in(mb_feat))
        hm = hm[0][:, None, :].expand(B, S, -1)

        hcur = self.cur_in(own_peer_64[:, :, -1, :])
        h = self.fuse(torch.cat((hcur, hf, hc, hm), dim=-1)) + self.stock
        n1 = self.norm1(h)
        h = h + self.attn1(n1, n1, n1, need_weights=False)[0]
        h = h + self.ff1(self.norm_ff1(h))
        n2 = self.norm2(h)
        h = h + self.attn2(n2, n2, n2, need_weights=False)[0]
        return self.head(h, vol, clock4, self.port, self.beta)


# ---- 3. ScaleBarsCleanV2: Clean V7-recipe Full-Tick 3-Scale (1, 4, 12) Candlestick + 50-Stock SwiGLU Transformer ----
class ScaleBarsCleanV2(nn.Module):
    def __init__(self, n_bar: int = 22, n_bars: int = 6, dim: int = 96):
        super().__init__()
        self.n_bar = n_bar
        self.n_bars = n_bars
        self.cur_in = nn.Sequential(nn.Linear(100, 72), nn.LayerNorm(72), nn.SiLU())
        self.bar_in = nn.Sequential(nn.Linear(3 * n_bar, 64), nn.LayerNorm(64), nn.SiLU())
        self.conv1 = nn.Conv1d(64, 128, kernel_size=2, dilation=1)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=2, dilation=2)
        self.bar_proj = nn.Linear(64, 64)

        self.fuse = nn.Sequential(nn.Linear(72 + 128, dim), nn.LayerNorm(dim), nn.SiLU(), nn.Dropout(0.12))
        self.stock = nn.Parameter(torch.zeros(50, dim))
        self.norm1 = nn.LayerNorm(dim)
        self.attn1 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.norm_ff1 = nn.LayerNorm(dim)
        self.ff1 = SwiGLU(dim, 144, drop=0.12)
        self.norm2 = nn.LayerNorm(dim)
        self.attn2 = nn.MultiheadAttention(dim, 4, dropout=0.10, batch_first=True)
        self.head = CleanV7StyleHead(dim, 4)
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward_packed(self, cur100: torch.Tensor, bars_3scale: torch.Tensor, vol: torch.Tensor, clock4: torch.Tensor):
        B, S, K, _ = bars_3scale.shape
        u = self.bar_in(bars_3scale).reshape(B * S, K, 64).transpose(1, 2)
        c1, g1 = self.conv1(F.pad(u, (1, 0))).chunk(2, dim=1)
        u = u + F.silu(c1) * torch.sigmoid(g1)
        c2, g2 = self.conv2(F.pad(u, (2, 0))).chunk(2, dim=1)
        u = u + F.silu(c2) * torch.sigmoid(g2)
        u = self.bar_proj(u.transpose(1, 2)).reshape(B, S, K, 64)
        hbar = torch.cat((u[:, :, -1, :], u.mean(dim=2)), dim=-1)
        hcur = self.cur_in(cur100)
        h = self.fuse(torch.cat((hcur, hbar), dim=-1)) + self.stock

        n1 = self.norm1(h)
        h = h + self.attn1(n1, n1, n1, need_weights=False)[0]
        h = h + self.ff1(self.norm_ff1(h))
        n2 = self.norm2(h)
        h = h + self.attn2(n2, n2, n2, need_weights=False)[0]
        return self.head(h, vol, clock4, self.port, self.beta)

    def forward_from_live_grid(self, grid_3x50x232: torch.Tensor, bars_vol_50: torch.Tensor, clock4: torch.Tensor):
        cur100 = grid_3x50x232[0:1, :, :100]
        b3 = grid_3x50x232[:, :, 100:].reshape(3, 50, self.n_bars, self.n_bar).permute(1, 2, 0, 3).reshape(1, 50, self.n_bars, 3 * self.n_bar)
        return self.forward_packed(cur100, b3, bars_vol_50[None], clock4)
