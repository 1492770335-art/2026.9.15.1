"""Device-agnostic multi-seed trainers and batched inference for all 8 neural expert families."""
from __future__ import annotations

import gc
from typing import Sequence
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from commit.network import EventNet, BookNet
from commit.new_experts import EventAttnNet, IntradaySeqNet
from commit.features import EVENT_LAGS, LONG_EVENT_LAGS, SEQ_FIELDS
from commit.pressure_bars import PressureNet, ScaleNet, GROUPS, PAIRS, BAR_FIELDS, BARS, SCALES, N_BAR
from commit.calibrated_side import SideNet, FIELDS as SIDE_FIELDS, RATIO as SIDE_RATIO
from commit.opening_panel import OpeningPanel
from commit.opening_blocks import _GRU300, PeerTCN, PeerLRU
from commit.side_law import summaries as side_law_summaries

from .geometry import (
    SCALE,
    moving_sum,
    exposure,
    return_geometry,
    causal_normalize_day,
    causal_scale_day,
)

BOOK_FIELDS = [
    0, 5, 7, 10, 11, 12, 13, 14, 16, 18, 20, 21, 22, 23, 24, 25,
    26, 27, 28, 29, 30, 31, 32, 34, 36, 37, 38, 39, 40, 41, 42,
    43, 46, 48, 50, 51, 52, 53, 54, 55, 56, 57, 60, 64, 68, 72,
    74, 75, 76, 77, 78, 79, 80, 81, 82,
]
BOOK_OBS = [11, 14, 16, 23, 26, 29, 34, 36, 38, 39, 40, 41, 42, 50, 51, 54, 55, 60, 64, 72, 74, 94]
GEOM_KEYS = ("tick", "spacing", "center", "scale")


def _amp_ctx(device: torch.device, dtype=torch.bfloat16):
    if device.type == "cuda":
        return torch.autocast(device_type="cuda", dtype=dtype)
    return torch.autocast(device_type="cpu", enabled=False)


def _clear_cache(device: torch.device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# 1. EventNet (10-lag quote-event GRU)
# ---------------------------------------------------------------------------
def _event_inputs(raw: np.ndarray, device: torch.device, lags: np.ndarray = EVENT_LAGS):
    time = np.arange(len(raw))
    raw16 = raw.astype(np.float16)
    quote = raw16[:, :, [0, 20, 23, 26, 38, 39, 41, 42]]
    changed = np.any(quote[1:] != quote[:-1], axis=2)
    event = np.vstack((np.ones((1, 50), bool), changed))
    count = event.cumsum(axis=0) - 1
    tick, code = np.nonzero(event)
    locations = np.zeros((len(raw), 50), np.int32)
    locations[count[tick, code], code] = tick
    indices = locations[np.maximum(0, count[:, :, None] - lags), np.arange(50)[None, :, None]]
    r = raw16[:, :, 0].astype(np.float64) - 0.00136
    price = r.cumsum(0)
    vol = np.sqrt((5.0 + moving_sum(r * r, 96)) / (np.minimum(time + 1, 96) + 5.0)[:, None]).clip(0.35, 4.0)
    spans = []
    for h in (5, 20, 60, 240):
        move = moving_sum(r, h) / np.sqrt(h)
        spans.extend((np.arcsinh(move / vol), np.arcsinh(move.mean(1, keepdims=True) - move)))
    frame = np.concatenate(
        (
            np.arcsinh(raw16[:, :, :83].astype(np.float32)),
            raw16[:, :, 83:].astype(np.float32) - 1.0,
            np.stack(spans + [np.log(vol)], axis=-1),
        ),
        axis=2,
    ).astype(np.float16)
    return tuple(
        torch.from_numpy(np.ascontiguousarray(a)).to(device)
        for a in (frame, indices, price.astype(np.float32), vol.astype(np.float32))
    )


def _event_gather(data, t: torch.Tensor):
    frame, ids, price, vol = data
    ix = ids[t].long()
    stocks = torch.arange(50, device=t.device)[None, :, None]
    elapsed = (t[:, None, None] - ix).float()
    own = price[t, :, None] - price[ix, stocks]
    m = price.mean(1)
    drift = m[t, None, None] - m[ix]
    context = torch.stack(
        (
            torch.log1p(elapsed) / 4.0,
            torch.asinh(own),
            torch.asinh(drift),
            torch.asinh((drift - own) / torch.sqrt(1.0 + elapsed)),
        ),
        dim=-1,
    )
    events = torch.cat((frame[ix, stocks].float(), context), dim=-1)
    return frame[t].float(), events, vol[t].clamp(0.5, 3.0)


def train_event_nets(dataset, train_days: Sequence[int], seeds: Sequence[int], device: torch.device) -> list[EventNet]:
    days = [_event_inputs(dataset.grid(d), device, EVENT_LAGS) for d in train_days]
    labels = [torch.from_numpy(dataset.labels(d)).to(device) for d in train_days]
    port = torch.from_numpy(exposure(dataset, train_days)[0][-4:] * np.sqrt(50.0)).to(device)
    beta = torch.from_numpy(return_geometry(dataset, train_days)[0]).to(device)
    n_dim = days[0][0].shape[-1]
    models: list[EventNet] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = EventNet(n_dim).to(device)
        net.port.copy_(port)
        net.beta.copy_(beta)
        ema = EventNet(n_dim).to(device)
        ema.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=0.00085, weight_decay=0.025)
        for ep in range(1, 13):
            batches = []
            for idx_d in range(len(days)):
                ticks = rng.permutation(np.arange((ep + idx_d) % 8, len(labels[idx_d]), 8))
                batches.extend((idx_d, ticks[k : k + 56]) for k in range(0, len(ticks), 56))
            rng.shuffle(batches)
            for idx_d, t in batches:
                ix = torch.as_tensor(t, device=device)
                x, events, vol = _event_gather(days[idx_d], ix)
                y = labels[idx_d][ix]
                ym = y.mean(1)
                with _amp_ctx(device, torch.float16):
                    _, z, m = net(x, events, vol)
                rel = y - net.beta[None, :, None] * ym[:, None]
                loss = F.smooth_l1_loss(z / vol[:, :, None], rel / vol[:, :, None], beta=1.15)
                loss = loss + 0.55 * F.smooth_l1_loss(m / vol.mean(1, keepdim=True), ym / vol.mean(1, keepdim=True), beta=0.5)
                loss = loss - 0.055 * F.cosine_similarity(z, rel, dim=1, eps=1e-5).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.02)
            if ep in (5, 9):
                for g in opt.param_groups:
                    g["lr"] *= 0.55
        models.append(ema.eval())
        del net, opt
    del days, labels
    _clear_cache(device)
    return models


@torch.inference_mode()
def infer_event_nets(nets: Sequence[EventNet], raw: np.ndarray, device: torch.device) -> np.ndarray:
    data = _event_inputs(raw, device, EVENT_LAGS)
    output = []
    for t in torch.arange(len(raw), device=device).split(56):
        valid = len(t)
        if valid < 56:
            t = torch.cat((t, t[-1:].expand(56 - valid)))
        args = _event_gather(data, t)
        pred = sum(net(*args)[0][:valid] for net in nets) / len(nets)
        output.append(pred.cpu().numpy())
    del data
    return np.concatenate(output)


# ---------------------------------------------------------------------------
# 2. EventAttnNet (11-lag event GRU + discrete f83-f99 emb + cross-stock attention)
# ---------------------------------------------------------------------------
def _event_attn_inputs(raw: np.ndarray, device: torch.device):
    frame, indices, price, vol = _event_inputs(raw, device, LONG_EVENT_LAGS)
    disc = torch.from_numpy(np.ascontiguousarray(np.clip(np.rint(raw[:, :, 83:100]), 0, 2).astype(np.uint8))).to(device)
    return frame, disc, indices, price, vol


def _event_attn_gather(data, t: torch.Tensor):
    frame, disc, ids, price, vol = data
    x, events, v = _event_gather((frame, ids, price, vol), t)
    return x, disc[t].long(), events, v


def train_event_attn_nets(
    dataset, train_days: Sequence[int], seeds: Sequence[int], device: torch.device
) -> list[EventAttnNet]:
    days = [_event_attn_inputs(dataset.grid(d), device) for d in train_days]
    labels = [torch.from_numpy(dataset.labels(d)).to(device) for d in train_days]
    port = torch.from_numpy(exposure(dataset, train_days)[0][-4:] * np.sqrt(50.0)).to(device)
    beta = torch.from_numpy(return_geometry(dataset, train_days)[0]).to(device)
    n_dim = days[0][0].shape[-1]
    models: list[EventAttnNet] = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = EventAttnNet(n_dim).to(device)
        net.port.copy_(port)
        net.beta.copy_(beta)
        ema = EventAttnNet(n_dim).to(device)
        ema.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=0.0008, weight_decay=0.03)
        for ep in range(1, 14):
            batches = []
            for idx_d in range(len(days)):
                ticks = rng.permutation(np.arange((ep + idx_d) % 6, len(labels[idx_d]), 6))
                batches.extend((idx_d, ticks[k : k + 56]) for k in range(0, len(ticks), 56))
            rng.shuffle(batches)
            for idx_d, t in batches:
                ix = torch.as_tensor(t, device=device)
                x, disc, events, vol = _event_attn_gather(days[idx_d], ix)
                y = labels[idx_d][ix]
                ym = y.mean(1)
                rel = y - net.beta[None, :, None] * ym[:, None]
                with _amp_ctx(device, torch.bfloat16):
                    _, z, m = net(x, disc, events, vol)
                loss = (
                    F.smooth_l1_loss(z / vol[:, :, None], rel / vol[:, :, None], beta=1.15)
                    + 0.55 * F.smooth_l1_loss(m / vol.mean(1, keepdim=True), ym / vol.mean(1, keepdim=True), beta=0.5)
                    - 0.055 * F.cosine_similarity(z, rel, dim=1, eps=1e-5).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.018)
            if ep in (5, 9):
                for g in opt.param_groups:
                    g["lr"] *= 0.55
        models.append(ema.eval())
        del net, opt
    del days, labels
    _clear_cache(device)
    return models


@torch.inference_mode()
def infer_event_attn_nets(nets: Sequence[EventAttnNet], raw: np.ndarray, device: torch.device) -> np.ndarray:
    data = _event_attn_inputs(raw, device)
    out = []
    for t in torch.arange(len(raw), device=device).split(56):
        args = _event_attn_gather(data, t)
        pred = sum(net(*args)[0] for net in nets) / len(nets)
        out.append(pred.cpu().numpy())
    del data
    return np.concatenate(out, axis=0)


# ---------------------------------------------------------------------------
# 3. IntradaySeqNet (100% ALL-TICK streaming fast+slow cross-stock GRU)
# ---------------------------------------------------------------------------
def _seq_day_features(raw: np.ndarray):
    n = len(raw)
    t = np.arange(n, dtype=np.float32)
    raw16 = raw.astype(np.float16)
    x = raw16.astype(np.float32)
    r = raw16[:, :, 0].astype(np.float64) - 0.00136
    vol = np.sqrt((6.0 + moving_sum(r * r, 96)) / (np.minimum(t + 1, 96) + 6.0)[:, None]).clip(0.4, 4.0)
    extra = [np.log(vol)]
    for h in (5, 20, 60, 180):
        mv = moving_sum(r, h) / np.sqrt(h)
        m_mean = mv.mean(axis=1, keepdims=True)
        m_std = mv.std(axis=1, keepdims=True).clip(0.05, None)
        extra.append(np.arcsinh(mv / vol))
        extra.append(np.clip((mv - m_mean) / m_std, -4.0, 4.0))
    cum = r.cumsum(axis=0) / np.sqrt(np.maximum(t + 1.0, 1.0))[:, None]
    cum_rel = (cum - cum.mean(axis=1, keepdims=True)) / cum.std(axis=1, keepdims=True).clip(0.05, None)
    extra.append(np.arcsinh(cum))
    extra.append(np.clip(cum_rel, -4.0, 4.0))
    phase = np.stack(
        (
            np.exp(-t / 300.0),
            t / 4680.0,
            (t >= 2401).astype(np.float32),
            np.sin(2.0 * np.pi * t / 2400.0),
            np.cos(2.0 * np.pi * t / 2400.0),
        ),
        axis=1,
    )
    phase_b = np.broadcast_to(phase[:, None, :], (n, 50, 5))
    sub = np.arcsinh(x[:, :, SEQ_FIELDS])
    sub_z = np.clip((sub - sub.mean(axis=1, keepdims=True)) / sub.std(axis=1, keepdims=True).clip(0.05, None), -4.0, 4.0)
    cont = np.concatenate(
        (
            np.arcsinh(x[:, :, :83]),
            sub_z,
            np.stack(extra, axis=-1).astype(np.float32),
            phase_b,
        ),
        axis=-1,
    ).clip(-10.0, 10.0).astype(np.float16)
    disc = np.clip(np.rint(x[:, :, 83:100]), 0, 2).astype(np.uint8)
    return cont, disc, vol.astype(np.float32)


def train_intraday_seq_nets(
    dataset, train_days: Sequence[int], seeds: Sequence[int], device: torch.device
) -> list[IntradaySeqNet]:
    feats_x, feats_d, feats_v, ys = [], [], [], []
    min_len = 10**9
    for d in train_days:
        c, di, v = _seq_day_features(dataset.grid(d))
        feats_x.append(c)
        feats_d.append(di)
        feats_v.append(v)
        ys.append(dataset.labels(d))
        min_len = min(min_len, len(c))
    X_all = torch.from_numpy(np.stack([a[:min_len] for a in feats_x], axis=0))
    D_all = torch.from_numpy(np.stack([a[:min_len] for a in feats_d], axis=0))
    V_all = torch.from_numpy(np.stack([a[:min_len] for a in feats_v], axis=0))
    Y_all = torch.from_numpy(np.stack([a[:min_len] for a in ys], axis=0))
    del feats_x, feats_d, feats_v, ys

    port = torch.from_numpy(exposure(dataset, train_days)[0][-4:] * np.sqrt(50.0)).to(device)
    beta = torch.from_numpy(return_geometry(dataset, train_days)[0]).to(device)
    n_cont = X_all.shape[-1]
    ratio = 0.161 / 0.272
    chunk = 96
    epochs = 24
    models: list[IntradaySeqNet] = []

    for seed in seeds:
        rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        net = IntradaySeqNet(n_cont).to(device)
        net.port.copy_(port)
        net.beta.copy_(beta)
        ema = IntradaySeqNet(n_cont).to(device)
        ema.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=1.0e-3, weight_decay=0.035)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1.2e-4)

        for ep in range(epochs):
            offset = int(rng.integers(0, 32)) if ep > 0 else 0
            states = None
            for t0 in range(offset, min_len - 16, chunk):
                t1 = min(t0 + chunk, min_len)
                xb = X_all[:, t0:t1].to(device, non_blocking=True).float()
                db = D_all[:, t0:t1].to(device, non_blocking=True).long()
                vb = V_all[:, t0:t1].to(device, non_blocking=True).clamp(0.5, 3.0)
                yb = Y_all[:, t0:t1].to(device, non_blocking=True)
                ym = yb.mean(dim=2)
                rel = yb - net.beta[None, None, :, None] * ym[:, :, None, :]
                if states is not None:
                    states = tuple(s.detach() for s in states)
                with _amp_ctx(device, torch.bfloat16):
                    _, z, m, z_res, m_res, states = net.forward_chunk(xb, db, vb, states)
                bt = z.shape[0] * z.shape[1]
                z2, rel2 = z.reshape(bt, 50, 3), rel.reshape(bt, 50, 3)
                m2, ym2, vb2 = m.reshape(bt, 3), ym.reshape(bt, 3), vb.reshape(bt, 50)
                rel_d = rel2[:, :, 2] - ratio * rel2[:, :, 1]
                mkt_d = ym2[:, 2] - ratio * ym2[:, 1]
                loss = (
                    F.smooth_l1_loss(z2 / vb2[:, :, None], rel2 / vb2[:, :, None], beta=1.15)
                    + 0.55 * F.smooth_l1_loss(m2 / vb2.mean(1, keepdim=True), ym2 / vb2.mean(1, keepdim=True), beta=0.5)
                    + 0.18 * (
                        F.smooth_l1_loss(z_res.reshape(bt, 50) / vb2, rel_d / vb2, beta=1.15)
                        + 0.5 * F.smooth_l1_loss(m_res.reshape(bt) / vb2.mean(1), mkt_d / vb2.mean(1), beta=0.5)
                    )
                    - 0.06 * F.cosine_similarity(z2, rel2, dim=1, eps=1e-5).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.015)
            sched.step()
        models.append(ema.eval())
        del net, opt
    del X_all, D_all, V_all, Y_all
    _clear_cache(device)
    return models


@torch.inference_mode()
def infer_intraday_seq_nets(nets: Sequence[IntradaySeqNet], raw: np.ndarray, device: torch.device) -> np.ndarray:
    c, di, v = _seq_day_features(raw)
    n = len(raw)
    out = np.zeros((n, 50, 3), dtype=np.float32)
    for net in nets:
        states = None
        for t0 in range(0, n, 128):
            t1 = min(t0 + 128, n)
            xb = torch.from_numpy(c[t0:t1])[None].to(device).float()
            db = torch.from_numpy(di[t0:t1])[None].to(device).long()
            vb = torch.from_numpy(v[t0:t1])[None].to(device).clamp(0.5, 3.0)
            tot, _, _, _, _, states = net.forward_chunk(xb, db, vb, states)
            out[t0:t1] += tot[0].cpu().numpy()
    out /= len(nets)
    return out


# ---------------------------------------------------------------------------
# 4. BookNet & 5. PressureNet
# ---------------------------------------------------------------------------
def _book_features(raw: np.ndarray, ticks: np.ndarray):
    raw16 = raw.astype(np.float16)
    returns = raw16[:, :, 0].astype(np.float64) - 0.00136
    length = len(raw)
    state = np.arcsinh(raw16[:, :, BOOK_FIELDS].astype(np.float32))
    prefix = np.concatenate((np.zeros_like(state[:1], dtype=np.float64), state.cumsum(0, dtype=np.float64)))
    parts = [
        np.arcsinh(raw16[ticks, :, :83].astype(np.float32)),
        raw16[ticks, :, 83:].astype(np.float32) - 1.0,
    ]
    for width in (5, 24, 120):
        left = np.maximum(0, ticks + 1 - width)
        average = (prefix[ticks + 1] - prefix[left]) / (ticks + 1 - left)[:, None, None]
        parts.append((state[ticks] - average).astype(np.float32))
    volatility = np.sqrt(
        (8.0 + moving_sum(returns * returns, 96)) / (np.minimum(np.arange(length) + 1, 96) + 8.0)[:, None]
    ).clip(0.45, 4.0)
    tail = [np.log(volatility[ticks])]
    for width in (5, 20, 60, 240):
        movement = moving_sum(returns, width)[ticks] / np.sqrt(width)
        tail.extend((np.arcsinh(movement), np.arcsinh((movement - movement.mean(1, keepdims=True)) / volatility[ticks])))
    tail.append(np.broadcast_to(np.exp(-ticks / 300.0)[:, None], volatility[ticks].shape))
    parts.append(np.stack(tail, axis=2).astype(np.float32))
    return np.concatenate(parts, axis=2).clip(-10.0, 10.0).astype(np.float16), volatility[ticks].astype(np.float32)


def _book_auxiliary(raw: np.ndarray, t: np.ndarray):
    f = np.arcsinh(raw[:, :, BOOK_OBS].astype(np.float32))
    prefix = np.concatenate((np.zeros_like(f[:1], dtype=np.float64), f.cumsum(0, dtype=np.float64)))
    out = []
    for lo, hi in ((1, 6), (6, 21), (21, 61)):
        avg = (prefix[t + hi] - prefix[t + lo]) / (hi - lo)
        out.append(np.clip(avg - f[t], -4.0, 4.0))
    return np.concatenate(out, axis=-1).astype(np.float16)


def _pressure_signed(raw: np.ndarray):
    raw16 = raw.astype(np.float16)

    def field(j):
        return np.arcsinh(raw16[:, :, j].astype(np.float32))

    separate = [field(k) for k in (0, 10, 11, 13, 14, 15, 34, 36, 38, 74)]
    groups = [sum(field(j) for j in g) / len(g) for g in GROUPS]
    differences = [field(i) - field(j) for i, j in PAIRS]
    return np.stack(separate + groups + differences, axis=2)


def _pressure_features(raw: np.ndarray, t: np.ndarray):
    s = _pressure_signed(raw)
    c = np.concatenate((np.zeros_like(s[:1], dtype=np.float64), s.cumsum(0, dtype=np.float64)))
    parts = [s[t]]
    ix = t + 1
    for a, b in ((1, 5), (5, 20), (20, 70), (70, 230)):
        hi = (ix - a).clip(0)
        lo = (ix - b).clip(0)
        parts.append(((c[hi] - c[lo]) / (hi - lo).clip(1)[:, None, None]).astype(np.float32))
    raw16 = raw.astype(np.float16)
    r = raw16[:, :, 0].astype(np.float64) - 0.00136
    vol = np.sqrt(
        (8.0 + moving_sum(r * r, 96)) / (8.0 + np.minimum(np.arange(len(r)) + 1, 96))[:, None]
    ).clip(0.45, 4.0)
    u = [
        np.log(0.15 + vol[t]),
        (moving_sum(np.abs(r) > 0.018, 64) / np.minimum(np.arange(len(r)) + 1, 64)[:, None])[t],
    ]
    for i, j in PAIRS:
        u.append(np.arcsinh(np.abs(raw16[t, :, i].astype(np.float64)) + np.abs(raw16[t, :, j].astype(np.float64))))
    for j in (7, 8, 9, 16, 37, 39, 40, 77, 78, 79, 80, 81, 82):
        u.append(np.arcsinh(raw16[t, :, j].astype(np.float64)))
    u.append(np.exp(-t[:, None] / 350.0) * np.ones((1, 50)))
    parts.append(np.stack(u, axis=2))
    return np.concatenate(parts, axis=2).clip(-8.0, 8.0).astype(np.float16), vol[t].astype(np.float32)


def _pressure_auxiliary(raw: np.ndarray, t: np.ndarray):
    s = _pressure_signed(raw)
    c = np.concatenate((np.zeros_like(s[:1], dtype=np.float64), s.cumsum(0, dtype=np.float64)))
    return np.concatenate(
        [((c[t + b] - c[t + a]) / (b - a) - s[t]).clip(-4.0, 4.0) for a, b in ((1, 6), (6, 21), (21, 61))],
        axis=2,
    ).astype(np.float16)


def _train_phase_family(dataset, train_days: Sequence[int], seeds: Sequence[int], device: torch.device, model_cls, feat_fn, aux_fn):
    ticks = [
        np.r_[np.arange(d % 2, 600, 2), np.arange(600 + d % 6, len(dataset.grid(d)) - 61, 6)]
        for d in train_days
    ]
    n = sum(len(t) for t in ticks)
    at = 0
    y = torch.empty(n, 50, 3, device=device)
    v = torch.empty(n, 50, device=device)
    aux = torch.empty(n, 50, 66, device=device, dtype=torch.float16)
    g = torch.empty(n, 1, device=device)
    x = None
    for d, t in zip(train_days, ticks):
        raw = dataset.grid(d)
        a, s = feat_fn(raw, t)
        if x is None:
            x = torch.empty(n, 50, a.shape[-1], device=device, dtype=torch.float16)
        sl = slice(at, at + len(t))
        at += len(t)
        x[sl].copy_(torch.from_numpy(a))
        y[sl].copy_(torch.from_numpy(dataset.labels(d)[t]))
        v[sl].copy_(torch.from_numpy((0.45 + 0.55 * s).clip(0.55, 3.0)))
        aux[sl].copy_(torch.from_numpy(aux_fn(raw, t)))
        g[sl].copy_(torch.from_numpy(np.exp(-t[:, None] / 400.0).astype(np.float32)))

    port = torch.from_numpy(exposure(dataset, train_days)[0][-4:] * np.sqrt(50.0)).to(device)
    beta = torch.from_numpy(return_geometry(dataset, train_days)[0]).to(device)
    models = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = model_cls(x.shape[-1]).to(device)
        net.port.copy_(port)
        net.beta.copy_(beta)
        ema = model_cls(x.shape[-1]).to(device)
        ema.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=0.0007, weight_decay=0.025)
        for ep in range(1, 17):
            for ids in torch.randperm(n, device=device).split(48):
                yy = y[ids]
                vol = v[ids]
                ym = yy.mean(1)
                yr = yy - net.beta[None, :, None] * ym[:, None]
                with _amp_ctx(device, torch.bfloat16):
                    _, delta, r, m = net(x[ids].float(), vol, g[ids])
                loss = (
                    F.smooth_l1_loss(r / vol[:, :, None], yr / vol[:, :, None], beta=1.25)
                    + 0.6 * F.smooth_l1_loss(m / vol.mean(1, keepdim=True), ym / vol.mean(1, keepdim=True), beta=0.45)
                    + 0.35 * F.smooth_l1_loss(delta.float(), aux[ids].float(), beta=0.6)
                    - 0.06 * F.cosine_similarity(r, yr, dim=1, eps=1e-5).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.016)
            if ep in (6, 11):
                for group in opt.param_groups:
                    group["lr"] *= 0.55
        models.append(ema.eval())
        del net, opt
    del x, y, v, aux, g
    _clear_cache(device)
    return models


@torch.inference_mode()
def _infer_phase_family(nets, raw: np.ndarray, device: torch.device, feat_fn) -> np.ndarray:
    n = len(raw)
    out = np.empty((n, 50, 3), np.float32)
    for k in range(4):
        t = np.arange(k, n, 4)
        a, v = feat_fn(raw, t)
        for i in range(0, len(t), 48):
            ti = t[i : i + 48]
            x = torch.from_numpy(a[i : i + 48]).to(device).float()
            vol = (0.45 + 0.55 * torch.from_numpy(v[i : i + 48]).to(device)).clamp(0.55, 3.0)
            g = torch.from_numpy(np.exp(-ti[:, None] / 400.0).astype(np.float32)).to(device)
            pred = sum(net(x, vol, g)[0] for net in nets) / len(nets)
            out[ti] = pred.cpu().numpy()
    return out


def train_book_nets(dataset, train_days: Sequence[int], seeds: Sequence[int], device: torch.device) -> list[BookNet]:
    return _train_phase_family(dataset, train_days, seeds, device, BookNet, _book_features, _book_auxiliary)


def infer_book_nets(nets: Sequence[BookNet], raw: np.ndarray, device: torch.device) -> np.ndarray:
    return _infer_phase_family(nets, raw, device, _book_features)


def train_pressure_nets(dataset, train_days: Sequence[int], seeds: Sequence[int], device: torch.device) -> list[PressureNet]:
    return _train_phase_family(dataset, train_days, seeds, device, PressureNet, _pressure_features, _pressure_auxiliary)


def infer_pressure_nets(nets: Sequence[PressureNet], raw: np.ndarray, device: torch.device) -> np.ndarray:
    return _infer_phase_family(nets, raw, device, _pressure_features)


# ---------------------------------------------------------------------------
# 6. ScaleNet (shared bar GRU)
# ---------------------------------------------------------------------------
class _ScaleDay:
    def __init__(self, raw: np.ndarray):
        self.raw = raw.astype(np.float16)
        r = self.raw[:, :, 0].astype(np.float64) - 0.00136
        self.price = np.concatenate((np.zeros_like(r[:1]), r.cumsum(0)))
        self.energy = np.concatenate((np.zeros_like(r[:1]), (r * r).cumsum(0)))
        self.active = np.concatenate((np.zeros_like(r[:1]), (np.abs(r) > 0.018).cumsum(0)))
        a = np.arcsinh(self.raw[:, :, BAR_FIELDS].astype(np.float32))
        self.cs = np.concatenate((np.zeros_like(a[:1], dtype=np.float64), a.cumsum(0, dtype=np.float64)))
        self.vol = np.sqrt(
            (10.0 + moving_sum(r * r, 128)) / (10.0 + np.minimum(np.arange(len(r)) + 1, 128))[:, None]
        ).clip(0.45, 4.0).astype(np.float32)

    def inputs(self, t: np.ndarray, w: int):
        now = np.arcsinh(self.raw[t, :, :83].astype(np.float32))
        pieces = [now, self.raw[t, :, 83:].astype(np.float32) - 1.0]
        v = self.vol[t]
        for k in reversed(range(BARS)):
            hi = np.maximum(t + 1 - w * k, 0)
            lo = np.maximum(t + 1 - w * (k + 1), 0)
            length = (hi - lo).clip(1)[:, None]
            ret = (self.price[hi] - self.price[lo]) / (np.sqrt(length) * v)
            energy = np.sqrt((self.energy[hi] - self.energy[lo]) / length) / v
            hit = (self.active[hi] - self.active[lo]) / length
            book = (self.cs[hi] - self.cs[lo]) / length[:, :, None]
            valid = np.broadcast_to(((hi - lo) / w)[:, None], v.shape)
            pieces.extend([book, np.stack((np.arcsinh(ret), np.log1p(energy), hit, valid), axis=2)])
        return np.concatenate(pieces, axis=2).clip(-8.0, 8.0).astype(np.float16), v


def _scale_meta(t: np.ndarray, w: int) -> np.ndarray:
    return np.stack(
        (np.full(len(t), np.log(w) / np.log(12.0)), np.exp(-t / 350.0), np.exp(-t / (10.0 * w))),
        axis=1,
    ).astype(np.float32)


def train_scale_nets(dataset, train_days: Sequence[int], seeds: Sequence[int], device: torch.device) -> list[ScaleNet]:
    port = torch.from_numpy(exposure(dataset, train_days)[0][-4:] * np.sqrt(50.0)).to(device)
    beta = torch.from_numpy(return_geometry(dataset, train_days)[0]).to(device)
    day_objs = [(_ScaleDay(dataset.grid(d)), dataset.labels(d)) for d in train_days]
    models: list[ScaleNet] = []
    for seed in seeds:
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        count = 0
        total = len(train_days) * len(SCALES) * 318
        data = torch.empty(total, 50, 100 + BARS * N_BAR, device=device, dtype=torch.float16)
        vol = torch.empty(total, 50, device=device)
        out = torch.empty_like(vol)
        ctx = torch.empty(total, 3, device=device)
        for day, y in day_objs:
            n = len(day.raw)
            for w in SCALES:
                h = 5 * w
                t = np.sort(np.r_[rng.choice(600, 95, replace=False), rng.choice(np.arange(600, n - h), 223, replace=False)])
                x, v = day.inputs(t, w)
                sl = slice(count, count + len(t))
                count += len(t)
                if w in (1, 4, 12):
                    j = (1, 4, 12).index(w)
                    target = y[t, :, j] / (SCALE[j] * np.sqrt(h))
                else:
                    target = (day.price[t + 1 + h] - day.price[t + 1]) / np.sqrt(h)
                data[sl].copy_(torch.from_numpy(x))
                vol[sl].copy_(torch.from_numpy((0.45 + 0.55 * v).clip(0.55, 3.0)))
                out[sl].copy_(torch.from_numpy(target.astype(np.float32)))
                ctx[sl].copy_(torch.from_numpy(_scale_meta(t, w)))
        net = ScaleNet().to(device)
        net.port.copy_(port)
        net.beta.copy_(beta)
        ema = ScaleNet().to(device)
        ema.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=0.0009, weight_decay=0.025)
        for ep in range(1, 13):
            for ids in torch.randperm(count, device=device).split(72):
                yy = out[ids]
                ym = yy.mean(1)
                yr = yy - net.beta * ym[:, None]
                vv = vol[ids]
                with _amp_ctx(device, torch.bfloat16):
                    loc, m = net(data[ids].float(), vv, ctx[ids])
                loss = (
                    F.smooth_l1_loss(loc / vv, yr / vv, beta=0.95)
                    + 0.58 * F.smooth_l1_loss(m / vv.mean(1), ym / vv.mean(1), beta=0.40)
                    - 0.048 * F.cosine_similarity(loc, yr, dim=1, eps=1e-5).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.015)
            if ep in (5, 9):
                for g in opt.param_groups:
                    g["lr"] *= 0.53
        models.append(ema.eval())
        del data, vol, out, ctx, net, opt
        _clear_cache(device)
    del day_objs
    return models


@torch.inference_mode()
def infer_scale_nets(nets: Sequence[ScaleNet], raw: np.ndarray, device: torch.device) -> np.ndarray:
    day = _ScaleDay(raw)
    out = np.empty((len(raw), 50, 3), np.float32)
    for j, w in enumerate((1, 4, 12)):
        for i in range(0, len(raw), 72):
            t = np.arange(i, min(i + 72, len(raw)))
            x, v = day.inputs(t, w)
            xt = torch.from_numpy(x).to(device).float()
            vt = (0.45 + 0.55 * torch.from_numpy(v).to(device)).clamp(0.55, 3.0)
            mt = torch.from_numpy(_scale_meta(t, w)).to(device)
            acc = None
            for net in nets:
                loc, m = net(xt, vt, mt)
                val = loc + net.beta * m[:, None]
                acc = val if acc is None else (acc + val)
            out[t, :, j] = (acc / len(nets)).cpu().numpy() * SCALE[j] * np.sqrt(5.0 * w)
    return out


# ---------------------------------------------------------------------------
# 7. SideNet (bid/ask distributional expert)
# ---------------------------------------------------------------------------
def _side_quotes(raw: np.ndarray, g: dict[str, np.ndarray]):
    n = len(raw)
    raw16 = raw.astype(np.float16)
    r = raw16[:, :, 0].astype(np.float64) - 0.00136
    spread = 1 + np.rint((raw16[:, :, 39].astype(np.float64) - g["spacing"][0]) / g["spacing"][1]).astype(np.int32)
    ds = np.vstack([np.zeros((1, 50), int), np.diff(spread, axis=0)])
    q = g["tick"].astype(np.float64).copy()
    bid = np.zeros((n, 50), np.float32)
    ask = np.zeros_like(bid)
    valid = np.zeros((n, 50), bool)
    quantum = np.empty_like(bid)
    for t in range(n):
        quantum[t] = q
        z = r[t] / q
        half = np.rint(z).astype(int)
        good = (np.abs(z - half) < 0.48) & ((half - ds[t]) % 2 == 0)
        valid[t] = good & (t > 0)
        bid[t] = np.where(valid[t], (half - ds[t]) * 0.5, 0.0)
        ask[t] = np.where(valid[t], (half + ds[t]) * 0.5, 0.0)
        single = (np.abs(z) > 0.66) & (np.abs(z) < 1.4)
        q += 0.11 * single * (np.abs(r[t]) - q)
    return spread, quantum, bid, ask, valid


def _side_frames(raw: np.ndarray, g: dict[str, np.ndarray]):
    sp, q, b, a, valid = _side_quotes(raw, g)
    raw16 = raw.astype(np.float16)
    n = len(raw)
    t = np.arange(n)
    x = np.arcsinh(raw16[:, :, SIDE_FIELDS].astype(np.float32))
    bu, au = np.split((x - g["center"]) / g["scale"], 2, axis=2)
    bu = np.tanh(bu * 0.72)
    au = np.tanh(au * 0.72)

    def field(i):
        return np.arcsinh(raw16[:, :, i].astype(np.float32))

    signed = np.stack((field(0), field(11), field(26), field(34), field(36), field(38), field(64), field(74)), axis=-1)
    shared = np.stack(
        (np.log1p(sp), np.log(q.clip(0.01, None)), valid, field(7), field(16), field(40), field(77), field(78)),
        axis=2,
    )
    r = raw16[:, :, 0].astype(np.float64) - 0.00136
    v = (0.45 + 0.55 * np.sqrt((8.0 + moving_sum(r * r, 96)) / (8.0 + np.minimum(t + 1, 96))[:, None])).clip(
        0.55, 3.0
    ).astype(np.float32)
    features = []
    for sign, move, other, sz, op in ((1, b, -a, bu, au), (-1, -a, b, au, bu)):
        last = np.maximum.accumulate(np.where(move != 0, t[:, None], 0), 0)
        age = np.log1p(t[:, None] - last) / 3.0
        old = np.concatenate((sz[:1], sz[:-1]))
        positive = 1.1 + sz
        flow = np.where(move[:, :, None] > 0, positive, np.where(move[:, :, None] < 0, -(1.1 + old), sz - old)) * valid[
            :, :, None
        ]
        reached = np.stack(
            (np.tanh(move / 2.0), np.tanh(other / 2.0), (move > 0).astype(float), (move < 0).astype(float), age),
            axis=2,
        )
        signal = np.concatenate((flow, sz - op, signed * sign, reached[:, :, :4]), axis=2).astype(np.float32)
        cs = np.concatenate((np.zeros_like(signal[:1], dtype=np.float64), signal.cumsum(0, dtype=np.float64)))
        parts = [signed * sign, sz, op, shared, reached.astype(np.float32), flow]
        for lo, hi in ((0, 5), (5, 22), (22, 85), (85, 280)):
            end_i = (t + 1 - lo).clip(0)
            left_i = (t + 1 - hi).clip(0)
            cnt = (end_i - left_i).clip(1)[:, None, None]
            parts.append(((cs[end_i] - cs[left_i]) / cnt).astype(np.float32))
        features.append(np.concatenate(parts, axis=2).clip(-8.0, 8.0).astype(np.float16))
    return features, v, sp, q


def _side_labels(y: np.ndarray, sp: np.ndarray, q: np.ndarray, v: np.ndarray, t: np.ndarray):
    move = np.stack([(sp[t + h] - sp[t]) * q[t] * SCALE[k] for k, h in enumerate((5, 20, 60))], axis=-1)
    mid = y[t]
    bid = (mid - move) / v[t, :, None]
    ask = (-mid - move) / v[t, :, None]

    def full(a):
        return np.concatenate((a, a[:, :, 2:3] - SIDE_RATIO * a[:, :, 1:2]), axis=2)

    return np.stack((full(bid), full(ask)), axis=2).astype(np.float32)


def _side_criterion(p: torch.Tensor, y: torch.Tensor, vol: torch.Tensor):
    pm = p.mean(1, keepdim=True)
    ym = y.mean(1, keepdim=True)
    return (
        F.smooth_l1_loss((p - pm) / vol[:, :, None], (y - ym) / vol[:, :, None], beta=1.2)
        + 0.55 * F.smooth_l1_loss(pm[:, 0] / vol.mean(1, keepdim=True), ym[:, 0] / vol.mean(1, keepdim=True), beta=0.5)
    )


def train_side_nets(
    dataset, train_days: Sequence[int], geo: dict[str, np.ndarray], seeds: Sequence[int], device: torch.device
) -> list[SideNet]:
    ts = [
        np.r_[np.arange(d % 2, 600, 2), np.arange(600 + d % 6, len(dataset.grid(d)) - 61, 6)]
        for d in train_days
    ]
    n = sum(len(t) for t in ts)
    start = 0
    y = torch.empty(n, 50, 3, device=device)
    v = torch.empty(n, 50, device=device)
    side = torch.empty(n, 50, 2, 4, device=device, dtype=torch.float16)
    x = None
    for d, t in zip(train_days, ts):
        raw = dataset.grid(d)
        xx, vol, sp, quantum = _side_frames(raw, geo)
        if x is None:
            x = torch.empty(n, 50, 2, xx[0].shape[-1], device=device, dtype=torch.float16)
        sl = slice(start, start + len(t))
        start += len(t)
        yy = dataset.labels(d)
        for j in (0, 1):
            x[sl, :, j].copy_(torch.from_numpy(xx[j][t]))
        side[sl].copy_(torch.from_numpy(_side_labels(yy, sp, quantum, vol, t)))
        y[sl].copy_(torch.from_numpy(yy[t]))
        v[sl].copy_(torch.from_numpy(vol[t]))
        del xx

    models: list[SideNet] = []
    for seed in seeds:
        torch.manual_seed(seed)
        net = SideNet(x.shape[-1]).to(device)
        for k in GEOM_KEYS:
            getattr(net, k).copy_(torch.from_numpy(geo[k]).to(device))
        ema = SideNet(x.shape[-1]).to(device)
        ema.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=0.0007, weight_decay=0.028)
        for ep in range(16):
            for ids in torch.randperm(n, device=device).split(40):
                yy = y[ids]
                target = side[ids].float()
                vol = v[ids]
                classes = (target > 0.20).long() - (target < -0.20).long() + 1
                with _amp_ctx(device, torch.bfloat16):
                    p, means, logits, cond = net(x[ids].float(), vol)
                chosen = cond.gather(-1, classes.unsqueeze(-1)).squeeze(-1)
                loss = (
                    0.78 * _side_criterion(p.float(), yy, vol)
                    + 0.45 * F.smooth_l1_loss(means, target, beta=1.35)
                    + 0.25 * F.cross_entropy(logits.reshape(-1, 3), classes.reshape(-1))
                    + 0.30 * F.smooth_l1_loss(chosen, target, beta=1.6)
                    - 0.065 * F.cosine_similarity(p - p.mean(1, keepdim=True), yy - yy.mean(1, keepdim=True), dim=1, eps=1e-5).mean()
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.017)
            if ep in (5, 10):
                for group in opt.param_groups:
                    group["lr"] *= 0.54
        models.append(ema.eval())
        del net, opt
    del x, y, v, side
    _clear_cache(device)
    return models


@torch.inference_mode()
def infer_side_nets(nets: Sequence[SideNet], raw: np.ndarray, device: torch.device) -> tuple[np.ndarray, np.ndarray]:
    g = {k: getattr(nets[0], k).detach().cpu().numpy() for k in GEOM_KEYS}
    xx, v, _, _ = _side_frames(raw, g)
    n = len(raw)
    pred = np.empty((n, 50, 3), np.float32)
    law = np.empty((n, 50, 40), np.float32)
    for start in range(0, n, 40):
        sl = slice(start, min(start + 40, n))
        z = torch.from_numpy(np.stack((xx[0][sl], xx[1][sl]), axis=2)).to(device).float()
        risk = torch.from_numpy(v[sl]).to(device)
        p_acc = None
        l_acc = None
        for net in nets:
            p, _, logits, cond = net(z, risk)
            lw = side_law_summaries(logits, cond, risk)
            p_acc = p if p_acc is None else (p_acc + p)
            l_acc = lw if l_acc is None else (l_acc + lw)
        pred[sl] = (p_acc / len(nets)).cpu().numpy()
        law[sl] = (l_acc / len(nets)).cpu().numpy()
    return pred, law


# ---------------------------------------------------------------------------
# 8. OpeningPanel (Market GRUs + PeerTCN + PeerLRU)
# ---------------------------------------------------------------------------
def _pad_day(arr: np.ndarray, window: int = 16) -> np.ndarray:
    pad = np.zeros((window - 1, *arr.shape[1:]), dtype=arr.dtype)
    return np.concatenate((pad, arr), axis=0)


def _pack_opening_days(
    days_x: list[np.ndarray],
    days_y: list[np.ndarray],
    device: torch.device,
    peer_graph: np.ndarray | None = None,
    days_scale: list[np.ndarray] | None = None,
):
    total_padded = sum(len(dx) + 15 for dx in days_x)
    total_rows = sum(len(dx) * 50 for dx in days_x)
    x_all = torch.zeros((total_padded, 50, 100), dtype=torch.float16, device=device)
    m_all = torch.zeros((total_padded, 100), dtype=torch.float16, device=device)
    s_all = torch.zeros((total_padded, 100), dtype=torch.float16, device=device)
    p_all = torch.zeros((total_padded, 50, 100), dtype=torch.float16, device=device) if peer_graph is not None else None
    t_row = torch.empty(total_rows, dtype=torch.int32, device=device)
    y_all = torch.empty((total_rows, 3), dtype=torch.float32, device=device)
    sc_all = torch.empty(total_rows, dtype=torch.float32, device=device) if days_scale is not None else None
    pg_t = torch.from_numpy(peer_graph).to(device).float() if peer_graph is not None else None

    offset = 0
    row_off = 0
    for idx, (dx, dy) in enumerate(zip(days_x, days_y)):
        T = len(dx)
        sl = slice(offset + 15, offset + 15 + T)
        px = torch.from_numpy(dx).to(device, dtype=torch.float16)
        x_all[sl].copy_(px)
        f = px.float()
        pm = f.mean(dim=1)
        ps = f.std(dim=1)
        m_all[sl].copy_(pm.half())
        s_all[sl].copy_(ps.half())
        if pg_t is not None and p_all is not None:
            p_all[sl].copy_((torch.einsum("ij,tjc->tic", pg_t, f) - pm[:, None, :]).half())
        del px, f, pm, ps
        r_sl = slice(row_off, row_off + T * 50)
        t_row[r_sl] = torch.arange(offset, offset + T, device=device, dtype=torch.int32).repeat_interleave(50)
        y_all[r_sl].copy_(torch.from_numpy(dy.reshape(-1, 3)))
        if sc_all is not None and days_scale is not None:
            sc_all[r_sl].copy_(torch.from_numpy(days_scale[idx].reshape(-1)))
        offset += T + 15
        row_off += T * 50
    k_row = torch.arange(50, device=device, dtype=torch.int32).repeat(total_rows // 50)
    return x_all, m_all, s_all, p_all, t_row, k_row, y_all, sc_all


def _train_gru300_rows(packed, target_idx: int, epochs: int, seed: int, device: torch.device, batch_size: int = 1024) -> _GRU300:
    x_all, m_all, s_all, _, t_row, k_row, y_all, _ = packed
    torch.manual_seed(seed)
    model = _GRU300(128).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    offsets = torch.arange(16, device=device, dtype=torch.int32)[None, :]
    n_rows = len(t_row)
    y_target = y_all[:, target_idx : target_idx + 1]
    for ep in range(epochs):
        model.train()
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + ep)
        perm = torch.randperm(n_rows, generator=gen, device=device)
        for start in range(0, n_rows, batch_size):
            idx = perm[start : start + batch_size]
            ti = (t_row[idx, None] + offsets).long()
            ki = k_row[idx, None].long()
            inp = torch.cat((x_all[ti, ki], m_all[ti], s_all[ti]), dim=-1).float()
            loss = F.mse_loss(model(inp), y_target[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model.eval()


def _train_peer_model_rows(model_cls, packed, epochs: int, seed: int, device: torch.device, batch_size: int = 1024):
    x_all, m_all, s_all, p_all, t_row, k_row, y_all, sc_all = packed
    torch.manual_seed(seed)
    model = model_cls().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
    offsets = torch.arange(16, device=device, dtype=torch.int32)[None, :]
    n_rows = len(t_row)
    y_target = y_all[:, 1:3]
    weight_mean = float(sc_all.double().square().reciprocal().mean().item())
    w_all = sc_all.square().reciprocal() / weight_mean
    task_w = torch.tensor([0.375, 0.625], device=device)
    for ep in range(epochs):
        model.train()
        gen = torch.Generator(device=device)
        gen.manual_seed(seed + ep)
        perm = torch.randperm(n_rows, generator=gen, device=device)
        for start in range(0, n_rows, batch_size):
            idx = perm[start : start + batch_size]
            ti = (t_row[idx, None] + offsets).long()
            ki = k_row[idx, None].long()
            inp = torch.cat((x_all[ti, ki], m_all[ti], s_all[ti], p_all[ti, ki]), dim=-1).float()
            pred = model(inp) * sc_all[idx, None]
            loss = (((pred - y_target[idx]).square() * task_w).sum(-1) * w_all[idx]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    return model.eval()


def train_opening_panel(
    dataset,
    train_days: Sequence[int],
    seeds: Sequence[int],
    norm_mu: np.ndarray,
    norm_sd: np.ndarray,
    scale_ref: float,
    peer_graph: np.ndarray,
    device: torch.device,
) -> OpeningPanel:
    days_y = [dataset.labels(d) for d in train_days]
    panel = OpeningPanel(len(seeds)).to(device)
    panel.norm_mu.copy_(torch.from_numpy(norm_mu).to(device))
    panel.norm_sd.copy_(torch.from_numpy(norm_sd).to(device))
    panel.scale_reference.fill_(float(scale_ref))
    panel.peer_graph.copy_(torch.from_numpy(peer_graph).to(device))

    days_raw = [dataset.grid(d) for d in train_days]
    packed_raw = _pack_opening_days(days_raw, days_y, device)
    for idx, seed in enumerate(seeds):
        m0 = _train_gru300_rows(packed_raw, 0, epochs=4, seed=seed, device=device)
        m1 = _train_gru300_rows(packed_raw, 1, epochs=2, seed=seed, device=device)
        target_list = panel.market if idx == 0 else panel.more_market[idx - 1]
        target_list[0].load_state_dict(m0.state_dict())
        target_list[1].load_state_dict(m1.state_dict())
        del m0, m1
    del packed_raw, days_raw
    _clear_cache(device)

    days_norm = [causal_normalize_day(dataset.grid(d), norm_mu, norm_sd) for d in train_days]
    days_sc = [causal_scale_day(dataset.grid(d), scale_ref) for d in train_days]
    packed_norm = _pack_opening_days(days_norm, days_y, device, peer_graph=peer_graph, days_scale=days_sc)
    for idx, seed in enumerate(seeds):
        m2 = _train_gru300_rows(packed_norm, 0, epochs=4, seed=seed, device=device)
        m3 = _train_gru300_rows(packed_norm, 1, epochs=2, seed=seed, device=device)
        tcn = _train_peer_model_rows(lambda: PeerTCN("local"), packed_norm, epochs=2, seed=seed, device=device)
        lru = _train_peer_model_rows(PeerLRU, packed_norm, epochs=2, seed=seed, device=device)
        if idx == 0:
            panel.market[2].load_state_dict(m2.state_dict())
            panel.market[3].load_state_dict(m3.state_dict())
            panel.tcn.load_state_dict(tcn.state_dict())
            panel.lru.load_state_dict(lru.state_dict())
        else:
            panel.more_market[idx - 1][2].load_state_dict(m2.state_dict())
            panel.more_market[idx - 1][3].load_state_dict(m3.state_dict())
            panel.more_tcn[idx - 1].load_state_dict(tcn.state_dict())
            panel.more_lru[idx - 1].load_state_dict(lru.state_dict())
        del m2, m3, tcn, lru
        print(f"  opening_panel n_days={len(train_days)} seed={seed} done", flush=True)

    del packed_norm, days_norm, days_sc, days_y
    _clear_cache(device)
    return panel.eval()


def _gpu_market_windows_t(padded_x_gpu: torch.Tensor, ticks_t: torch.Tensor, offsets_t: torch.Tensor) -> torch.Tensor:
    win = padded_x_gpu[ticks_t[:, None] + offsets_t].float()
    m = win.mean(dim=2, keepdim=True)
    s = win.std(dim=2, keepdim=True)
    feat = torch.cat((win, m.expand_as(win), s.expand_as(win)), dim=-1)
    return feat.permute(0, 2, 1, 3).reshape(-1, 16, 300)


def _gpu_peer_windows_t(
    padded_norm_gpu: torch.Tensor, ticks_t: torch.Tensor, offsets_t: torch.Tensor, peer_graph_t: torch.Tensor
) -> torch.Tensor:
    z = padded_norm_gpu[ticks_t[:, None] + offsets_t].float()
    m = z.mean(dim=2, keepdim=True)
    s = z.std(dim=2, keepdim=True)
    peers = (torch.einsum("ij,btjc->btic", peer_graph_t, z) - m).to(torch.float16).float()
    feat = torch.cat((z, m.expand_as(z), s.expand_as(z), peers), dim=-1)
    return feat.permute(0, 2, 1, 3).reshape(-1, 16, 400)


@torch.inference_mode()
def infer_opening_panel(panel: OpeningPanel, raw: np.ndarray, device: torch.device, batch_ticks: int = 48) -> np.ndarray:
    norm_mu = panel.norm_mu.detach().cpu().numpy()
    norm_sd = panel.norm_sd.detach().cpu().numpy()
    scale_ref = float(panel.scale_reference.detach().cpu().item())
    peer_graph_t = panel.peer_graph.to(device).float()
    offsets_t = torch.arange(16, dtype=torch.long, device=device)[None, :]

    p_raw_gpu = torch.from_numpy(_pad_day(raw)).to(device)
    p_norm_gpu = torch.from_numpy(_pad_day(causal_normalize_day(raw, norm_mu, norm_sd))).to(device)
    scale = causal_scale_day(raw, scale_ref)
    n = len(raw)
    out = np.empty((n, 50, 8), dtype=np.float32)
    for start in range(0, n, batch_ticks):
        ticks = np.arange(start, min(start + batch_ticks, n))
        ticks_t = torch.as_tensor(ticks, dtype=torch.long, device=device)
        raw_w = _gpu_market_windows_t(p_raw_gpu, ticks_t, offsets_t)
        norm_w = _gpu_market_windows_t(p_norm_gpu, ticks_t, offsets_t)
        peer_w = _gpu_peer_windows_t(p_norm_gpu, ticks_t, offsets_t, peer_graph_t)
        vals = panel.encode(raw_w, norm_w, peer_w).reshape(len(ticks), 50, 8).cpu().numpy()
        vals[:, :, 4:] *= scale[ticks, :, None]
        out[ticks] = vals
    del p_raw_gpu, p_norm_gpu
    return out
