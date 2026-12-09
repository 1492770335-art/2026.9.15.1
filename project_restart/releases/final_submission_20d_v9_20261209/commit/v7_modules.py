"""Self-contained V7 breakthrough modules: STCrossNet, InterleavedSTNet, BookNetV2 (all 100% CUDA-Graph & BF16 safe)."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

AUX_HORIZONS = (5, 10, 20, 40, 60, 120)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden: int, drop: float = 0.12):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden * 2)
        self.w3 = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(self.drop(F.silu(a) * b))


class STCrossNet(nn.Module):
    def __init__(self, in_dim: int = 100):
        super().__init__()
        self.fine_in = nn.Sequential(nn.Linear(in_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.fine_gru = nn.GRU(64, 64, batch_first=True)
        self.coarse_in = nn.Sequential(nn.Linear(in_dim * 2, 64), nn.LayerNorm(64), nn.SiLU())
        self.coarse_gru = nn.GRU(64, 64, batch_first=True)
        self.cur_in = nn.Sequential(nn.Linear(in_dim, 64), nn.LayerNorm(64), nn.SiLU())
        self.fuse = nn.Sequential(nn.Linear(192, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.12))
        self.stock = nn.Parameter(torch.zeros(50, 96))

        self.norm1 = nn.LayerNorm(96)
        self.attn1 = nn.MultiheadAttention(96, 4, dropout=0.10, batch_first=True)
        self.norm_ff1 = nn.LayerNorm(96)
        self.ff1 = SwiGLU(96, 144, drop=0.12)

        self.norm2 = nn.LayerNorm(96)
        self.attn2 = nn.MultiheadAttention(96, 4, dropout=0.10, batch_first=True)

        self.factors = nn.Linear(96, 24)
        self.reg = nn.Sequential(nn.Linear(144 + 4, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.15))
        self.idio = nn.Linear(96, 6)
        self.market = nn.Sequential(
            nn.Linear(144 + 4, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.20), nn.Linear(64, 6)
        )
        self.aux = nn.Linear(96, len(AUX_HORIZONS))
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward(self, z_hist, vol, clock):
        B, S, W, D = z_hist.shape
        fine = self.fine_in(z_hist[:, :, -16:, :]).reshape(B * S, 16, 64)
        _, hf = self.fine_gru(fine)
        hf = hf[0].reshape(B, S, 64)

        bars = z_hist.reshape(B, S, 16, 4, D)
        bar_feat = torch.cat((bars.mean(dim=3), bars[:, :, :, -1, :] - bars[:, :, :, 0, :]), dim=-1)
        coarse = self.coarse_in(bar_feat).reshape(B * S, 16, 64)
        _, hc = self.coarse_gru(coarse)
        hc = hc[0].reshape(B, S, 64)

        hcur = self.cur_in(z_hist[:, :, -1, :])
        h = self.fuse(torch.cat((hcur, hf, hc), dim=-1)) + self.stock

        n1 = self.norm1(h)
        h = h + self.attn1(n1, n1, n1, need_weights=False)[0]
        h = h + self.ff1(self.norm_ff1(h))
        n2 = self.norm2(h)
        h = h + self.attn2(n2, n2, n2, need_weights=False)[0]

        z = self.factors(h)
        f = self.port @ z
        m = z.mean(1, keepdim=True)
        clk_s = clock[:, None, :].expand(B, S, -1)
        out = self.reg(torch.cat((h, self.port.T @ f, m.expand_as(z), clk_s), dim=2))

        gate = clock[:, :1]
        a, b = self.idio(out).chunk(2, dim=-1)
        loc = (a + gate[:, None, :] * b) * vol[:, :, None]
        loc = loc - loc.mean(1, keepdim=True)

        m_in = torch.cat((m[:, 0], z.std(1, unbiased=False), f.flatten(1), clock), dim=1)
        am, bm = self.market(m_in).chunk(2, dim=-1)
        mkt = (am + gate * bm) * vol.mean(1, keepdim=True)
        return loc + self.beta[None, :, None] * mkt[:, None, :], self.aux(out), loc, mkt


class InterleavedSTBlock(nn.Module):
    def __init__(self, dim: int, dilations: tuple[int, int]):
        super().__init__()
        self.d1, self.d2 = dilations
        self.norm1 = nn.LayerNorm(dim)
        self.exp1 = nn.Linear(dim, dim * 2)
        self.conv1 = nn.Conv1d(dim * 2, dim * 2, kernel_size=2, dilation=self.d1, groups=dim * 2)
        self.proj1 = nn.Linear(dim, dim)

        self.norm2 = nn.LayerNorm(dim)
        self.exp2 = nn.Linear(dim, dim * 2)
        self.conv2 = nn.Conv1d(dim * 2, dim * 2, kernel_size=2, dilation=self.d2, groups=dim * 2)
        self.proj2 = nn.Linear(dim, dim)

        self.sp_norm = nn.LayerNorm(dim)
        self.sp_msg = nn.Linear(dim, 16)
        self.sp_out = nn.Linear(32, dim)

    def _tconv(self, x, norm, exp, conv, proj, d):
        B, S, W, C = x.shape
        u = exp(norm(x)).reshape(B * S, W, C * 2).transpose(1, 2)
        u = conv(F.pad(u, (d, 0))).transpose(1, 2)
        c, g = u.chunk(2, dim=-1)
        return x + proj(F.silu(c) * torch.sigmoid(g)).reshape(B, S, W, C)

    def forward(self, x, port):
        x = self._tconv(x, self.norm1, self.exp1, self.conv1, self.proj1, self.d1)
        x = self._tconv(x, self.norm2, self.exp2, self.conv2, self.proj2, self.d2)
        v = self.sp_msg(self.sp_norm(x))
        m = v.mean(dim=1, keepdim=True).expand_as(v)
        fac = torch.einsum("ks,bswc->bkwc", port, v)
        fac_back = torch.einsum("sk,bkwc->bswc", port.T, fac)
        return x + self.sp_out(torch.cat((m, fac_back), dim=-1))


class InterleavedSTNet(nn.Module):
    def __init__(self, in_dim: int = 100, dim: int = 64):
        super().__init__()
        self.input = nn.Sequential(nn.Linear(in_dim, dim), nn.LayerNorm(dim), nn.SiLU())
        self.stock = nn.Parameter(torch.zeros(50, dim))
        self.b1 = InterleavedSTBlock(dim, (1, 2))
        self.b2 = InterleavedSTBlock(dim, (4, 8))
        self.b3 = InterleavedSTBlock(dim, (16, 32))

        self.head_proj = nn.Sequential(nn.Linear(dim * 2, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.12))
        self.norm_a = nn.LayerNorm(96)
        self.attn = nn.MultiheadAttention(96, 4, dropout=0.10, batch_first=True)
        self.factors = nn.Linear(96, 24)
        self.reg = nn.Sequential(nn.Linear(144 + 4, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.15))
        self.idio = nn.Linear(96, 6)
        self.market = nn.Sequential(
            nn.Linear(144 + 4, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.20), nn.Linear(64, 6)
        )
        self.aux = nn.Linear(96, len(AUX_HORIZONS))
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward(self, z_hist, vol, clock):
        B, S, W, D = z_hist.shape
        h = self.input(z_hist) + self.stock[None, :, None, :]
        h = self.b1(h, self.port)
        h = self.b2(h, self.port)
        h = self.b3(h, self.port)
        h_last = torch.cat((h[:, :, -1, :], h[:, :, -8:, :].mean(dim=2)), dim=-1)
        s = self.head_proj(h_last)
        na = self.norm_a(s)
        s = s + self.attn(na, na, na, need_weights=False)[0]

        z = self.factors(s)
        f = self.port @ z
        m = z.mean(1, keepdim=True)
        clk_s = clock[:, None, :].expand(B, S, -1)
        out = self.reg(torch.cat((s, self.port.T @ f, m.expand_as(z), clk_s), dim=2))

        gate = clock[:, :1]
        a, b = self.idio(out).chunk(2, dim=-1)
        loc = (a + gate[:, None, :] * b) * vol[:, :, None]
        loc = loc - loc.mean(1, keepdim=True)

        m_in = torch.cat((m[:, 0], z.std(1, unbiased=False), f.flatten(1), clock), dim=1)
        am, bm = self.market(m_in).chunk(2, dim=-1)
        mkt = (am + gate * bm) * vol.mean(1, keepdim=True)
        return loc + self.beta[None, :, None] * mkt[:, None, :], self.aux(out), loc, mkt


class BookNetV2(nn.Module):
    def __init__(self, n: int = 275):
        super().__init__()
        self.current = nn.Sequential(
            nn.Linear(n, 160), nn.LayerNorm(160), nn.SiLU(), nn.Dropout(0.12), nn.Linear(160, 96)
        )
        self.stock = nn.Parameter(torch.zeros(50, 96))
        self.norm1 = nn.LayerNorm(96)
        self.attn1 = nn.MultiheadAttention(96, 4, dropout=0.10, batch_first=True)
        self.norm_ff1 = nn.LayerNorm(96)
        self.ff1 = SwiGLU(96, 160, drop=0.12)
        self.norm2 = nn.LayerNorm(96)
        self.attn2 = nn.MultiheadAttention(96, 4, dropout=0.10, batch_first=True)
        self.factors = nn.Linear(96, 24)
        self.reg = nn.Sequential(nn.Linear(144 + 4, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.15))
        self.idio = nn.Linear(96, 6)
        self.market = nn.Sequential(
            nn.Linear(144 + 4, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.20), nn.Linear(64, 6)
        )
        self.aux = nn.Linear(96, len(AUX_HORIZONS))
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward(self, x, vol, clock):
        B, S, _ = x.shape
        h = self.current(x) + self.stock
        n1 = self.norm1(h)
        h = h + self.attn1(n1, n1, n1, need_weights=False)[0]
        h = h + self.ff1(self.norm_ff1(h))
        n2 = self.norm2(h)
        h = h + self.attn2(n2, n2, n2, need_weights=False)[0]

        z = self.factors(h)
        f = self.port @ z
        m = z.mean(1, keepdim=True)
        clk_s = clock[:, None, :].expand(B, S, -1)
        out = self.reg(torch.cat((h, self.port.T @ f, m.expand_as(z), clk_s), dim=2))

        gate = clock[:, :1]
        a, b = self.idio(out).chunk(2, dim=-1)
        loc = (a + gate[:, None, :] * b) * vol[:, :, None]
        loc = loc - loc.mean(1, keepdim=True)

        m_in = torch.cat((m[:, 0], z.std(1, unbiased=False), f.flatten(1), clock), dim=1)
        am, bm = self.market(m_in).chunk(2, dim=-1)
        mkt = (am + gate * bm) * vol.mean(1, keepdim=True)
        return loc + self.beta[None, :, None] * mkt[:, None, :], self.aux(out), loc, mkt
