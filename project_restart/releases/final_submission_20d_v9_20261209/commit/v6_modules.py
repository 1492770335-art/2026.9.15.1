"""Self-contained V6 expert modules: PeerTCN64, PeerGRU32, EventNetLong, dual-budget VolumeClockState, VolumeClockNet."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .opening_blocks import CausalGatedBlock

VOL_BUDGETS = (4.0, 16.0, 56.0, 180.0)
VOL_BUDGETS_LONG = (12.0, 48.0, 180.0, 600.0)


class PeerTCN64(nn.Module):
    """64-tick dilated CausalGatedBlock TCN (dilations 1,2,4,8,16,32 -> exact 64-tick receptive field)."""
    def __init__(self):
        super().__init__()
        self.head1 = nn.Linear(128, 1)
        self.head2 = nn.Linear(128, 1)
        self.input = nn.Linear(400, 128)
        with torch.no_grad():
            self.input.weight[:, 300:] = 0.0
        self.blocks = nn.ModuleList([CausalGatedBlock(d) for d in (1, 2, 4, 8, 16, 32)])

    def forward(self, x):
        h = self.input(x)
        for blk in self.blocks:
            h = blk(h)
        last = h[:, -1]
        return torch.cat((self.head1(last), self.head2(last)), dim=-1)


class PeerGRU32(nn.Module):
    def __init__(self, hidden: int = 128):
        super().__init__()
        self.input = nn.Linear(400, hidden)
        with torch.no_grad():
            self.input.weight[:, 300:] = 0.0
        self.norm = nn.LayerNorm(hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head1 = nn.Linear(hidden, 1)
        self.head2 = nn.Linear(hidden, 1)

    def forward(self, x):
        h = F.silu(self.norm(self.input(x)))
        out, _ = self.gru(h)
        last = out[:, -1]
        return torch.cat((self.head1(last), self.head2(last)), dim=-1)


class EventNetLong(nn.Module):
    def __init__(self, n: int = 109):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n + 4, 72), nn.LayerNorm(72), nn.SiLU())
        self.rnn = nn.GRU(72, 96, batch_first=True)
        self.current = nn.Sequential(nn.Linear(n, 80), nn.LayerNorm(80), nn.SiLU())
        self.message = nn.Linear(176, 40)
        self.head = nn.Sequential(
            nn.LayerNorm(256), nn.Linear(256, 128), nn.SiLU(), nn.Dropout(0.16), nn.Linear(128, 3)
        )
        self.common = nn.Sequential(
            nn.Linear(200, 80), nn.LayerNorm(80), nn.SiLU(), nn.Dropout(0.22), nn.Linear(80, 3)
        )
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward(self, x, events, vol):
        b, s, k, _ = events.shape
        encoded = self.encoder(events).reshape(b * s, k, -1)
        _, last = self.rnn(encoded)
        h = torch.cat((self.current(x), last[0].reshape(b, s, -1)), dim=-1)
        v = self.message(h)
        m = v.mean(1, keepdim=True)
        factors = self.port @ v
        local = self.head(torch.cat((h, m.expand_as(v), self.port.T @ factors), dim=-1)) * vol[:, :, None]
        local = local - local.mean(1, keepdim=True)
        market = self.common(torch.cat((m[:, 0], factors.flatten(1)), dim=1)) * vol.mean(1, keepdim=True)
        return local + self.beta[None, :, None] * market[:, None, :], local, market


def _pack_vc_feats(flow_ema, vol_ema, dur_ema, budgets, now, move_s):
    sums = flow_ema / np.maximum(vol_ema, 0.25)[:, :, None]
    v_s = np.arcsinh(sums)
    speed = np.clip(np.log((dur_ema + 0.5) / (budgets[:, None] + 0.5)), -3.5, 3.5)
    pieces = [now]
    for bi in range(4):
        vb = v_s[bi]
        pieces.extend((vb, vb[:, :5] * speed[bi, :, None], vb[:, :5] * move_s))
    return np.clip(np.concatenate(pieces, axis=1), -8.0, 8.0).astype(np.float16).astype(np.float32)


class VolumeClockState:
    def __init__(self, spacing, floor, rate, q_coef, keys0, vals0, keys1, vals1, dual_budgets: bool = False):
        self.spacing = np.asarray(spacing, dtype=np.float64)
        self.floor = np.asarray(floor, dtype=np.float64)
        self.rate = np.asarray(rate, dtype=np.float64)
        self.q_coef = np.asarray(q_coef, dtype=np.float64)
        self.keys0 = np.asarray(keys0, dtype=np.float64)
        self.vals0 = np.asarray(vals0, dtype=np.float64)
        self.keys1 = np.asarray(keys1, dtype=np.float64)
        self.vals1 = np.asarray(vals1, dtype=np.float64)
        self.budgets = np.array(VOL_BUDGETS, dtype=np.float64)
        self.dual_budgets = bool(dual_budgets)
        self.budgets_long = np.array(VOL_BUDGETS_LONG, dtype=np.float64)
        self.reset()

    def reset(self):
        self.tick = -1
        self.prev_sp = None
        self.prev_q = None
        self.flow_ema = np.zeros((4, 50, 13), dtype=np.float64)
        self.vol_ema = np.zeros((4, 50), dtype=np.float64)
        self.dur_ema = np.zeros((4, 50), dtype=np.float64)
        if self.dual_budgets:
            self.flow_ema_l = np.zeros((4, 50, 13), dtype=np.float64)
            self.vol_ema_l = np.zeros((4, 50), dtype=np.float64)
            self.dur_ema_l = np.zeros((4, 50), dtype=np.float64)
        self.r_sq_ring = np.zeros((97, 50), dtype=np.float64)

    def observe(self, raw_f32: np.ndarray):
        self.tick += 1
        t = self.tick
        n = t + 1
        x16 = raw_f32.astype(np.float16).astype(np.float64)
        sp = 1.0 + np.rint((x16[:, 39] - self.spacing[0]) / self.spacing[1])
        ds = np.zeros(50, dtype=np.float64) if self.prev_sp is None else (sp - self.prev_sp)
        self.prev_sp = sp.copy()

        total = np.maximum(x16[:, 8] - self.floor[0], 0.0)
        m0 = np.where(x16[:, 54] > self.floor[1], np.interp(x16[:, 54], self.keys0, self.vals0), 0.0)
        m1 = np.where(x16[:, 55] > self.floor[2], np.interp(x16[:, 55], self.keys1, self.vals1), 0.0)
        both_m = m0 + m1
        left = total * np.divide(m0, both_m, out=np.full(50, 0.5), where=both_m > 0)
        right = total - left

        bid_r = x16[:, 77] == self.floor[3]
        ask_r = x16[:, 78] == self.floor[4]
        num = self.q_coef[0] * x16[:, 40] + self.q_coef[1]
        q = np.clip(np.divide(num, sp, out=np.where(num >= 0, 10.0, 0.01), where=sp != 0), 0.01, 10.0)
        prev_q = q if self.prev_q is None else self.prev_q
        self.prev_q = q.copy()

        r = x16[:, 0] - 0.00136
        self.r_sq_ring[n % 97] = self.r_sq_ring[t % 97] + r * r
        sq96 = self.r_sq_ring[n % 97] - self.r_sq_ring[max(0, n - 96) % 97]
        vol96 = np.clip(np.sqrt((8.0 + sq96) / (min(n, 96) + 8.0)), 0.45, 4.0)

        ratio = r / np.sqrt(q * prev_q)
        parity = np.rint(ds).astype(np.int64) % 2
        half = 2.0 * np.rint((ratio - parity) * 0.5) + parity
        half = np.where(bid_r & ~ask_r, -ds, np.where(ask_r & ~bid_r, ds, np.where(bid_r & ask_r, half, 0.0)))
        if t == 0:
            b = np.zeros(50, dtype=np.float64); a = np.zeros(50, dtype=np.float64)
        else:
            b = (half - ds) * 0.5; a = (half + ds) * 0.5

        left_s = left / self.rate
        right_s = right / self.rate
        vol = left_s + right_s
        side = np.divide(left_s - right_s, vol, out=np.zeros(50), where=vol > 0)
        signed = left_s - right_s
        on = vol > 0
        both = (left_s > 0) & (right_s > 0)
        bid_lost = b < 0
        ask_lost = a > 0

        flowvec = np.stack((
            signed,
            left_s * ask_lost - right_s * bid_lost,
            left_s * (a == 0) - right_s * (b == 0),
            left_s * (a < 0) - right_s * (b > 0),
            vol * np.sign(a + b),
            np.sign(a + b) * (~on),
            np.sign(a) * (~(left_s > 0)) + np.sign(b) * (~(right_s > 0)),
            np.tanh((b + a) / 3.0),
            signed / np.sqrt(np.maximum(sp, 1.0)),
            signed * both,
            vol * (np.sign(b) + np.sign(a)) * 0.5,
            signed * np.log1p(np.maximum(sp, 0.0)),
            side * vol * np.clip(np.abs(b) + np.abs(a), 0.0, 5.0) / 3.0,
        ), axis=1)

        now = np.stack((
            side, np.arcsinh(signed), np.tanh(b / 3.0), np.tanh(a / 3.0),
            np.log1p(np.maximum(sp, 0.0)), np.log(q), np.log1p(vol),
            side * both, side * ((a + b) == 0),
        ), axis=1)

        move_s = np.tanh((a + b) / 3.0)[:, None]
        decay = np.exp(-vol[None, :] / self.budgets[:, None])
        self.flow_ema = decay[:, :, None] * self.flow_ema + flowvec[None, :, :]
        self.vol_ema = decay * self.vol_ema + vol[None, :]
        self.dur_ema = decay * self.dur_ema + 1.0
        feat_s = _pack_vc_feats(self.flow_ema, self.vol_ema, self.dur_ema, self.budgets, now, move_s)

        if self.dual_budgets:
            decay_l = np.exp(-vol[None, :] / self.budgets_long[:, None])
            self.flow_ema_l = decay_l[:, :, None] * self.flow_ema_l + flowvec[None, :, :]
            self.vol_ema_l = decay_l * self.vol_ema_l + vol[None, :]
            self.dur_ema_l = decay_l * self.dur_ema_l + 1.0
            feat_l = _pack_vc_feats(self.flow_ema_l, self.vol_ema_l, self.dur_ema_l, self.budgets_long, now, move_s)
            return feat_s, feat_l, vol96.astype(np.float32)

        return feat_s, vol96.astype(np.float32)


class VolumeClockNet(nn.Module):
    def __init__(self, in_dim: int = 101):
        super().__init__()
        self.current = nn.Sequential(
            nn.Linear(in_dim, 128), nn.LayerNorm(128), nn.SiLU(), nn.Dropout(0.12), nn.Linear(128, 96)
        )
        self.stock = nn.Parameter(torch.zeros(50, 96))
        self.norm = nn.LayerNorm(96)
        self.attn = nn.MultiheadAttention(96, 4, dropout=0.1, batch_first=True)
        self.factors = nn.Linear(96, 24)
        self.reg = nn.Sequential(nn.Linear(144, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.15))
        self.idio = nn.Linear(96, 6)
        self.market = nn.Sequential(
            nn.Linear(144, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.20), nn.Linear(64, 6)
        )
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward(self, x, vol, gate):
        h = self.current(x) + self.stock
        n = self.norm(h)
        h = h + self.attn(n, n, n, need_weights=False)[0]
        z = self.factors(h)
        f = self.port @ z
        m = z.mean(1, keepdim=True)
        out = self.reg(torch.cat((h, self.port.T @ f, m.expand_as(z)), dim=2))
        a, b = self.idio(out).chunk(2, dim=-1)
        loc = (a + gate[:, None, :] * b) * vol[:, :, None]
        loc = loc - loc.mean(1, keepdim=True)
        a, b = self.market(torch.cat((m[:, 0], z.std(1, unbiased=False), f.flatten(1)), dim=1)).chunk(2, dim=-1)
        market = (a + gate * b) * vol.mean(1, keepdim=True)
        return loc + self.beta[None, :, None] * market[:, None, :], loc, market
