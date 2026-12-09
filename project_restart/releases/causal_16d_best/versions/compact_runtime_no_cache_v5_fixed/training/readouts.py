"""Strictly in-memory chronological readout and residual-stage fitting on rolling days 8-15."""
from __future__ import annotations

import numpy as np
import torch

from commit.features import design as book_design, phase_features, opening_features, LAGS
from commit.y3_trees import inputs as tree_inputs, predict as tree_predict
from commit.side_law import design as side_law_design
from commit.matured_skill import MaturedSkill, design as skill_design
from commit.book_cycle import BookCycle
from commit.peer_settlement import Settlement, peer_signal
from commit.partial_curve import PartialCurve

WEIGHTS_SCORE = np.array([0.2, 0.3, 0.5], dtype=np.float64)


def corr_single(preds: list[np.ndarray], labels: list[np.ndarray]) -> float:
    p = np.concatenate([a.ravel() for a in preds]).astype(np.float64)
    y = np.concatenate([a.ravel() for a in labels]).astype(np.float64)
    pv = p - p.mean()
    yv = y - y.mean()
    denom = np.sqrt(np.dot(pv, pv) * np.dot(yv, yv))
    return float(np.dot(pv, yv) / denom) if denom > 0 else 0.0


def pooled_corr(preds: list[np.ndarray], labels: list[np.ndarray]) -> np.ndarray:
    return np.array(
        [corr_single([a[:, :, j] for a in preds], [b[:, :, j] for b in labels]) for j in range(3)],
        dtype=np.float64,
    )


def weighted_score(corr3: np.ndarray) -> float:
    return float(corr3 @ WEIGHTS_SCORE)


def solve_ridge(gram: np.ndarray, rhs: np.ndarray, reg_scale: float | np.ndarray, eps: float = 1e-8) -> np.ndarray:
    diag = np.diag(gram).clip(eps, None)
    return np.linalg.solve(gram + np.diag(reg_scale * diag + eps), rhs)


def _day_weights(days: list[int], y_by_day: dict[int, np.ndarray]) -> dict[int, np.ndarray]:
    """Inverse-variance day-balancing weights per target so volatile days do not dominate 8-day OLS."""
    vars_all = np.stack([y_by_day[d].astype(np.float64).var(axis=(0, 1)) for d in days], axis=0)  # [D, 3]
    med = np.median(vars_all, axis=0)
    w = np.clip(med[None, :] / np.maximum(vars_all, 1e-6), 0.4, 2.5)
    w /= w.mean(axis=0, keepdims=True)
    return {d: w[i] for i, d in enumerate(days)}


def _select_inner_target(
    base_val: dict[int, np.ndarray],
    y_val: dict[int, np.ndarray],
    j: int,
    candidates: list[tuple],
    eval_fn,
    allow_small_fold_dip: float = 1.5e-4,
):
    """Select best candidate for target j using inner chronological folds (12-13) and (14-15)."""
    base_a = corr_single([base_val[d][:, :, j] for d in (12, 13)], [y_val[d][:, :, j] for d in (12, 13)])
    base_b = corr_single([base_val[d][:, :, j] for d in (14, 15)], [y_val[d][:, :, j] for d in (14, 15)])
    base_all = corr_single([base_val[d][:, :, j] for d in (12, 13, 14, 15)], [y_val[d][:, :, j] for d in (12, 13, 14, 15)])
    best_cfg = None
    best_gain = 0.0
    for cfg in candidates:
        delta = eval_fn(cfg)
        ca = corr_single([base_val[d][:, :, j] + delta[d] for d in (12, 13)], [y_val[d][:, :, j] for d in (12, 13)])
        cb = corr_single([base_val[d][:, :, j] + delta[d] for d in (14, 15)], [y_val[d][:, :, j] for d in (14, 15)])
        call = corr_single(
            [base_val[d][:, :, j] + delta[d] for d in (12, 13, 14, 15)],
            [y_val[d][:, :, j] for d in (12, 13, 14, 15)],
        )
        ga, gb, gall = ca - base_a, cb - base_b, call - base_all
        if gall > best_gain and min(ga, gb) > -allow_small_fold_dip and max(ga, gb) > 0:
            best_gain = gall
            best_cfg = cfg
    return best_cfg, best_gain


def build_base_fields(
    raw: np.ndarray,
    p_event: np.ndarray,
    p_phase: np.ndarray,
    p_pressure: np.ndarray,
    p_bars: np.ndarray,
    p_open: np.ndarray,
    graph: np.ndarray,
) -> np.ndarray:
    """Exact batch equivalent of CompactEventModel._fields / JointExperts.features -> [T, 50, 217]."""
    n = len(raw)
    ticks = np.arange(n)
    r = raw[:, :, 0].astype(np.float16).astype(np.float64) - 0.00136
    total = np.concatenate((np.zeros((1, 50), dtype=np.float64), r.cumsum(0)))
    hist_idx = np.maximum(ticks[:, None] - LAGS[None, :], 0)
    history = p_event[hist_idx]
    move = total[ticks[:, None] + 1] - total[hist_idx + 1]
    own, peer = book_design(p_event, history, move, ticks, raw, graph)
    parts = [
        own,
        peer,
        phase_features(p_phase, p_event, graph, ticks),
        phase_features(p_pressure, p_event, graph, ticks),
        phase_features(p_bars, p_event, graph, ticks),
        opening_features(p_open, graph, ticks),
    ]
    return np.concatenate(parts, axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 0: Low-dimensional 6-expert OOF consensus teacher (100% raw data!)
# ---------------------------------------------------------------------------
def build_oof_consensus_teacher(
    days: list[int],
    p_event_by_day: dict[int, np.ndarray],
    p_phase_by_day: dict[int, np.ndarray],
    p_pressure_by_day: dict[int, np.ndarray],
    p_bars_by_day: dict[int, np.ndarray],
    p_side_by_day: dict[int, np.ndarray],
    p_open_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
) -> tuple[dict[int, np.ndarray], dict]:
    """Fit a low-variance 6-expert consensus strictly out-of-sample on rolling days 8-15.

    Used ONLY as an in-pipeline self-distillation target denoiser for high-dimensional
    downstream readouts (Stage 1 linear 217-dim & Stage 2 symmetric trees).
    """
    dw = _day_weights(days, y_by_day)
    # Build compact expert matrix per day: 5 three-target experts (15) + 8 opening heads = 23 cols
    x_by_day = {}
    rel_stats, com_stats = {}, {}
    for d in days:
        X = np.concatenate(
            (
                p_event_by_day[d],
                p_phase_by_day[d],
                p_pressure_by_day[d],
                p_bars_by_day[d],
                p_side_by_day[d],
                p_open_by_day[d],
            ),
            axis=-1,
        ).astype(np.float64)
        x_by_day[d] = X
        m = X.mean(axis=1, keepdims=True)
        xr = (X - m).reshape(-1, 23)
        xc = m[:, 0, :]
        y = y_by_day[d].astype(np.float64)
        ym = y.mean(axis=1)
        yr = (y - ym[:, None, :]).reshape(-1, 3)
        rel_stats[d] = (xr.T @ xr, xr.T @ yr)
        com_stats[d] = (xc.T @ xc, xc.T @ ym)

    def _fit_sub(sub_days, reg_r=0.15, reg_c=0.8):
        wr = np.zeros((23, 3), dtype=np.float64)
        wc = np.zeros((23, 3), dtype=np.float64)
        for j in range(3):
            gr = sum(dw[d][j] * rel_stats[d][0] for d in sub_days)
            rr = sum(dw[d][j] * rel_stats[d][1][:, j] for d in sub_days)
            gc = sum(dw[d][j] * com_stats[d][0] for d in sub_days)
            rc = sum(dw[d][j] * com_stats[d][1][:, j] for d in sub_days)
            wr[:, j] = solve_ridge(gr, rr, reg_r)
            wc[:, j] = solve_ridge(gc, rc, reg_c)
        return wr, wc

    def _apply(d, wr, wc):
        X = x_by_day[d]
        m = X.mean(axis=1, keepdims=True)
        return ((X - m) @ wr + m @ wc).astype(np.float32)

    # Leave-two-days-out OOF consensus across all 8 rolling days (zero in-sample target leakage!)
    teacher_oof = {}
    blocks = ([8, 9], [10, 11], [12, 13], [14, 15])
    for blk in blocks:
        train_d = [d for d in days if d not in blk]
        wr, wc = _fit_sub(train_d)
        for d in blk:
            teacher_oof[d] = _apply(d, wr, wc)

    c = pooled_corr([teacher_oof[d] for d in days], [y_by_day[d] for d in days])
    return teacher_oof, {"oof_8_15_corr": c.tolist(), "oof_8_15_score": weighted_score(c)}


# ---------------------------------------------------------------------------
# Stage 1: Day-balanced, self-distilled per-target linear readout (217 dims)
# ---------------------------------------------------------------------------
def fit_linear_readout(
    days: list[int],
    feats_by_day: dict[int, np.ndarray],
    p_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
    teacher_by_day: dict[int, np.ndarray] | None = None,
):
    d_dim = feats_by_day[days[0]].shape[-1]
    dw = _day_weights(days, y_by_day)

    # Precompute day Gram matrices + RHS for BOTH raw y and self-distilled teacher
    rel_gram, rel_rhs_y, rel_rhs_t = {}, {}, {}
    com_gram, com_rhs_y, com_rhs_t = {}, {}, {}
    for d in days:
        f = feats_by_day[d].astype(np.float64)
        avg = f.mean(axis=1, keepdims=True)
        rel = (f - avg).reshape(-1, d_dim)
        com = avg[:, 0, :]
        p = p_by_day[d].astype(np.float64)

        res_y = y_by_day[d].astype(np.float64) - p
        res_ym = res_y.mean(axis=1)
        res_yr = (res_y - res_ym[:, None, :]).reshape(-1, 3)

        rel_gram[d] = rel.T @ rel
        rel_rhs_y[d] = rel.T @ res_yr
        com_gram[d] = com.T @ com
        com_rhs_y[d] = com.T @ res_ym

        if teacher_by_day is not None:
            res_t = teacher_by_day[d].astype(np.float64) - p
            res_tm = res_t.mean(axis=1)
            res_tr = (res_t - res_tm[:, None, :]).reshape(-1, 3)
            rel_rhs_t[d] = rel.T @ res_tr
            com_rhs_t[d] = com.T @ res_tm
        else:
            rel_rhs_t[d] = rel_rhs_y[d]
            com_rhs_t[d] = com_rhs_y[d]

    def _pen_vec(base_reg: float, raw_mult: float) -> np.ndarray:
        vec = np.full(d_dim, base_reg, dtype=np.float64)
        # Penalize only the 100 raw current-frame columns (3:103), preserving lags42/aligned3/peer18 (103:166) and experts!
        vec[3:103] *= raw_mult
        return vec

    def _fit_rel_col(sub_days, j, reg_r, raw_mult, alpha_t):
        gr = sum(dw[d][j] * rel_gram[d] for d in sub_days)
        rr = sum(dw[d][j] * ((1.0 - alpha_t) * rel_rhs_y[d][:, j] + alpha_t * rel_rhs_t[d][:, j]) for d in sub_days)
        return solve_ridge(gr, rr, _pen_vec(reg_r, raw_mult)).astype(np.float32)

    def _fit_com_col(sub_days, j, reg_c, raw_mult, alpha_t):
        gc = sum(dw[d][j] * com_gram[d] for d in sub_days)
        rc = sum(dw[d][j] * ((1.0 - alpha_t) * com_rhs_y[d][:, j] + alpha_t * com_rhs_t[d][:, j]) for d in sub_days)
        return solve_ridge(gc, rc, _pen_vec(reg_c, raw_mult)).astype(np.float32)

    wr_full = np.zeros((d_dim, 3), dtype=np.float32)
    wc_full = np.zeros((d_dim, 3), dtype=np.float32)
    oof_preds = {d: np.zeros_like(p_by_day[d]) for d in days}
    chosen = {}
    alpha_grid = (0.0, 0.25, 0.5, 0.7) if teacher_by_day is not None else (0.0,)

    for j in range(3):
        # 1a. Select best relative ridge + self-distillation blend alpha strictly against TRUE RAW y on inner OOF
        best_cr, best_hr = -1e9, (0.5, 4.0, 0.0)
        for alpha_t in alpha_grid:
            for mult_r in (1.0, 4.0, 16.0):
                for reg_r in (0.05, 0.2, 0.6, 2.0, 6.0, 18.0):
                    wra = _fit_rel_col([8, 9, 10, 11], j, reg_r, mult_r, alpha_t)
                    wrb = _fit_rel_col([8, 9, 10, 11, 12, 13], j, reg_r, mult_r, alpha_t)
                    pv, yv = [], []
                    for d in (12, 13, 14, 15):
                        w = wra if d in (12, 13) else wrb
                        f = feats_by_day[d]
                        avg = f.mean(axis=1, keepdims=True)
                        p_j = p_by_day[d][:, :, j]
                        pr = (p_j - p_j.mean(axis=1, keepdims=True)) + (f - avg) @ w
                        yj = y_by_day[d][:, :, j]
                        pv.append(pr)
                        yv.append(yj - yj.mean(axis=1, keepdims=True))
                    sc = corr_single(pv, yv)
                    if sc > best_cr:
                        best_cr = sc
                        best_hr = (reg_r, mult_r, alpha_t)

        # 1b. Select best market (common) ridge + self-distillation blend alpha strictly against TRUE RAW y on inner OOF
        best_cc, best_hc = -1e9, (1.5, 16.0, 0.0)
        for alpha_t in alpha_grid:
            for mult_c in (1.0, 4.0, 16.0, 64.0):
                for reg_c in (0.15, 0.5, 1.5, 5.0, 15.0, 45.0):
                    wca = _fit_com_col([8, 9, 10, 11], j, reg_c, mult_c, alpha_t)
                    wcb = _fit_com_col([8, 9, 10, 11, 12, 13], j, reg_c, mult_c, alpha_t)
                    pv, yv = [], []
                    for d in (12, 13, 14, 15):
                        w = wca if d in (12, 13) else wcb
                        avg = feats_by_day[d].mean(axis=1)
                        pm = p_by_day[d][:, :, j].mean(axis=1) + avg @ w
                        pv.append(pm)
                        yv.append(y_by_day[d][:, :, j].mean(axis=1))
                    sc = corr_single(pv, yv)
                    if sc > best_cc:
                        best_cc = sc
                        best_hc = (reg_c, mult_c, alpha_t)

        reg_r, mult_r, alpha_r = best_hr
        reg_c, mult_c, alpha_c = best_hc
        wra = _fit_rel_col([8, 9, 10, 11], j, reg_r, mult_r, alpha_r)
        wrb = _fit_rel_col([8, 9, 10, 11, 12, 13], j, reg_r, mult_r, alpha_r)
        wrc = _fit_rel_col([12, 13, 14, 15], j, reg_r, mult_r, alpha_r)
        wca = _fit_com_col([8, 9, 10, 11], j, reg_c, mult_c, alpha_c)
        wcb = _fit_com_col([8, 9, 10, 11, 12, 13], j, reg_c, mult_c, alpha_c)
        wcc = _fit_com_col([12, 13, 14, 15], j, reg_c, mult_c, alpha_c)

        # 1c. Optimize relative vs market scaling for total Pearson correlation on inner OOF
        parts_val = {}
        for d in (12, 13, 14, 15):
            wr_d = wra if d in (12, 13) else wrb
            wc_d = wca if d in (12, 13) else wcb
            f = feats_by_day[d]
            avg = f.mean(axis=1, keepdims=True)
            parts_val[d] = (p_by_day[d][:, :, j], ((f - avg) @ wr_d).astype(np.float32), (avg @ wc_d).astype(np.float32))
        best_tot, best_scales = -1e9, (1.0, 1.0)
        yv_tot = [y_by_day[d][:, :, j] for d in (12, 13, 14, 15)]
        for sr in (0.65, 0.8, 0.9, 1.0, 1.1):
            for sc_m in (0.65, 0.8, 1.0, 1.2, 1.4):
                pv_tot = [parts_val[d][0] + sr * parts_val[d][1] + sc_m * parts_val[d][2] for d in (12, 13, 14, 15)]
                val = corr_single(pv_tot, yv_tot)
                if val > best_tot:
                    best_tot = val
                    best_scales = (sr, sc_m)

        sr, sc_m = best_scales
        wr_full[:, j] = (_fit_rel_col(days, j, reg_r, mult_r, alpha_r) * sr).astype(np.float32)
        wc_full[:, j] = (_fit_com_col(days, j, reg_c, mult_c, alpha_c) * sc_m).astype(np.float32)
        for d in days:
            wr_d = wra if d in (12, 13) else (wrb if d in (14, 15) else wrc)
            wc_d = wca if d in (12, 13) else (wcb if d in (14, 15) else wcc)
            f = feats_by_day[d]
            avg = f.mean(axis=1, keepdims=True)
            oof_preds[d][:, :, j] = (p_by_day[d][:, :, j] + sr * ((f - avg) @ wr_d) + sc_m * (avg @ wc_d)).astype(np.float32)
        chosen[f"y{j}"] = {
            "reg_r": reg_r, "mult_r": mult_r, "alpha_r": alpha_r,
            "reg_c": reg_c, "mult_c": mult_c, "alpha_c": alpha_c,
            "scale_r": sr, "scale_c": sc_m, "inner_rel": best_cr, "inner_mkt": best_cc, "inner_corr": best_tot,
        }

    inner_score = weighted_score(pooled_corr([oof_preds[d] for d in (12, 13, 14, 15)], [y_by_day[d] for d in (12, 13, 14, 15)]))
    chosen["inner_oof_score"] = inner_score
    return wr_full, wc_full, oof_preds, chosen


# ---------------------------------------------------------------------------
# Stage 2: Self-distilled, Huber-clipped oblivious depth-5 GBDT for Y3 residual
# ---------------------------------------------------------------------------
def _fit_oblivious_gbdt(
    x_np: np.ndarray,
    y_np: np.ndarray,
    count: int = 160,
    depth: int = 5,
    lr: float = 0.025,
    l2: float = 1200.0,
    huber_clip: float = 2.5,
    n_bins: int = 15,
    seed: int = 910,
    device: torch.device | None = None,
):
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    n_rows, n_feat = x_np.shape

    qs = np.linspace(0.06, 0.94, n_bins)
    sub_idx = rng.choice(n_rows, size=min(n_rows, 20000), replace=False)
    borders_pool = np.quantile(x_np[sub_idx], qs, axis=0).astype(np.float32)

    x_t = torch.from_numpy(x_np).to(device)
    y_t = torch.from_numpy(y_np.astype(np.float32)).to(device)
    bias = float(y_t.clamp(-huber_clip, huber_clip).mean().item())
    residual = y_t - bias

    x_bins = torch.empty((n_rows, n_feat), dtype=torch.uint8, device=device)
    b_t = torch.from_numpy(borders_pool).to(device)
    for f0 in range(0, n_feat, 32):
        f1 = min(f0 + 32, n_feat)
        xb = (x_t[:, f0:f1, None] > b_t[:, f0:f1].T[None, :, :]).sum(dim=-1, dtype=torch.uint8)
        x_bins[:, f0:f1] = xb

    tree_features = np.zeros((count, depth), dtype=np.int64)
    tree_borders = np.zeros((count, depth), dtype=np.float32)
    tree_leaves = np.zeros((count, 2 ** depth), dtype=np.float64)
    n_cand = min(64, n_feat)

    for m in range(count):
        row_mask = torch.from_numpy(rng.random(n_rows) < 0.75).to(device)
        g_sub = residual[row_mask].clamp(-huber_clip, huber_clip)
        xb_sub = x_bins[row_mask]
        n_sub = int(g_sub.shape[0])
        leaf_id = torch.zeros(n_sub, dtype=torch.long, device=device)
        full_leaf_id = torch.zeros(n_rows, dtype=torch.long, device=device)
        cand_feats = rng.choice(n_feat, size=n_cand, replace=False)

        for d_lvl in range(depth):
            n_leaves = 1 << d_lvl
            tot_g = torch.zeros(n_leaves, device=device).scatter_add_(0, leaf_id, g_sub)
            tot_c = torch.zeros(n_leaves, device=device).scatter_add_(0, leaf_id, torch.ones_like(g_sub))

            best_gain = -1.0
            best_f = int(cand_feats[0])
            best_b = n_bins // 2

            for f_idx in cand_feats:
                col = xb_sub[:, f_idx]
                flat_idx = leaf_id * (n_bins + 1) + col.long()
                size_hist = n_leaves * (n_bins + 1)
                h_g = torch.zeros(size_hist, device=device).scatter_add_(0, flat_idx, g_sub).view(n_leaves, n_bins + 1)
                h_c = torch.zeros(size_hist, device=device).scatter_add_(0, flat_idx, torch.ones_like(g_sub)).view(n_leaves, n_bins + 1)
                left_g = h_g.cumsum(dim=1)[:, :-1]
                left_c = h_c.cumsum(dim=1)[:, :-1]
                right_g = tot_g[:, None] - left_g
                right_c = tot_c[:, None] - left_c
                gain = (left_g * left_g) / (left_c + l2) + (right_g * right_g) / (right_c + l2)
                val, b_idx = torch.max(gain.sum(dim=0), dim=0)
                v_float = float(val.item())
                if v_float > best_gain:
                    best_gain = v_float
                    best_f = int(f_idx)
                    best_b = int(b_idx.item())

            tree_features[m, d_lvl] = best_f
            border_val = float(borders_pool[best_b, best_f])
            tree_borders[m, d_lvl] = border_val
            go_right_sub = (x_t[row_mask, best_f] > border_val).long()
            leaf_id = leaf_id | (go_right_sub << d_lvl)
            go_right_full = (x_t[:, best_f] > border_val).long()
            full_leaf_id = full_leaf_id | (go_right_full << d_lvl)

        n_total_leaves = 1 << depth
        leaf_g = torch.zeros(n_total_leaves, device=device).scatter_add_(0, leaf_id, g_sub)
        leaf_c = torch.zeros(n_total_leaves, device=device).scatter_add_(0, leaf_id, torch.ones_like(g_sub))
        leaves = (lr * leaf_g / (leaf_c + l2)).clamp(-0.15, 0.15)
        tree_leaves[m] = leaves.detach().cpu().numpy().astype(np.float64)
        residual = residual - leaves[full_leaf_id]

    del x_t, y_t, residual, x_bins, b_t
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return tree_features, tree_borders, tree_leaves, bias


def fit_y3_trees(
    days: list[int],
    feats_by_day: dict[int, np.ndarray],
    p_by_day: dict[int, np.ndarray],
    pred_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
    projectors: np.ndarray,
    device: torch.device,
    teacher_by_day: dict[int, np.ndarray] | None = None,
    count: int = 160,
    depth: int = 5,
):
    z_by_day = {}
    res_by_day = {}
    alpha_t = 0.5 if teacher_by_day is not None else 0.0
    for d in days:
        t = np.arange((d * 3) % 7, len(p_by_day[d]), 7)
        z = tree_inputs(feats_by_day[d][t], p_by_day[d][t], pred_by_day[d][t], projectors)
        z_by_day[d] = z.reshape(-1, z.shape[-1])
        tgt = (1.0 - alpha_t) * y_by_day[d][t, :, 2] + alpha_t * (
            teacher_by_day[d][t, :, 2] if teacher_by_day is not None else y_by_day[d][t, :, 2]
        )
        res_by_day[d] = (tgt - pred_by_day[d][t, :, 2]).reshape(-1)

    def _fit_on(sub_days):
        x = np.concatenate([z_by_day[d] for d in sub_days], axis=0)
        r = np.concatenate([res_by_day[d] for d in sub_days], axis=0)
        return _fit_oblivious_gbdt(x, r, count=count, depth=depth, device=device)

    def _eval_day(d, tables):
        n = len(p_by_day[d])
        out = np.empty((n, 50), dtype=np.float32)
        for i in range(0, n, 256):
            sl = slice(i, min(i + 256, n))
            z = tree_inputs(feats_by_day[d][sl], p_by_day[d][sl], pred_by_day[d][sl], projectors)
            out[sl] = tree_predict(tables, z.reshape(-1, z.shape[-1])).reshape(-1, 50)
        return out

    fa, ba, la, bia = _fit_on([8, 9, 10, 11])
    fb, bb, lb, bib = _fit_on([8, 9, 10, 11, 12, 13])
    raw_delta = {}
    for d in (12, 13):
        raw_delta[d] = _eval_day(d, (fa, ba, la, 1.0, bia))
    for d in (14, 15):
        raw_delta[d] = _eval_day(d, (fb, bb, lb, 1.0, bib))

    best_cfg, best_gain = _select_inner_target(
        pred_by_day,
        y_by_day,
        2,
        [(s,) for s in (0.1, 0.2, 0.3, 0.45, 0.65, 0.85, 1.0)],
        lambda cfg: {d: cfg[0] * raw_delta[d] for d in (12, 13, 14, 15)},
    )
    best_scale = float(best_cfg[0]) if best_cfg is not None else 0.0

    tf, tb, tl, tbias = _fit_on(days)
    tables = (tf, tb, tl, best_scale, float(tbias * best_scale))
    preds_out = {}
    if best_scale > 0:
        fc, bc, lc, bic = _fit_on([12, 13, 14, 15])
        for d in (8, 9, 10, 11):
            raw_delta[d] = _eval_day(d, (fc, bc, lc, 1.0, bic))
    for d in days:
        q = pred_by_day[d].copy()
        if best_scale > 0:
            q[:, :, 2] += best_scale * raw_delta[d]
        preds_out[d] = q
    return tables, preds_out, {"tree_scale": best_scale, "alpha_t": alpha_t, "inner_y2_gain": best_gain}


# ---------------------------------------------------------------------------
# Stage 3: CalibratedSide (strict OOF opening cal + per-target refine)
# ---------------------------------------------------------------------------
def _opening_calibration_features(base: np.ndarray):
    n = len(base)
    cs = np.concatenate((np.zeros((1, 50, 3), dtype=np.float64), base.cumsum(0, dtype=np.float64)))
    idx = np.arange(1, n + 1)
    parts = []
    for h in (1, 4, 16, 64, 256):
        left = np.maximum(0, idx - h)
        avg = ((cs[idx] - cs[left]) / (idx - left)[:, None, None]).astype(np.float32)
        m = avg.mean(axis=1, keepdims=True)
        parts.extend((avg - m, np.broadcast_to(m, avg.shape)))
    x_part = np.concatenate(parts, axis=-1)
    rel = base - base.mean(axis=1, keepdims=True)
    strength = (np.abs(rel) / np.sqrt((rel * rel).mean(axis=1, keepdims=True)).clip(0.01)).clip(max=3.0) - 1.0
    curved = (rel[:, :, :, None] * strength[:, :, None, :]).reshape(n, 50, 9)
    x_adj = np.concatenate((rel, curved - curved.mean(axis=1, keepdims=True)), axis=-1)
    return x_part.astype(np.float32), x_adj.astype(np.float32)


def _apply_calibrated_open(values: np.ndarray, projection: np.ndarray, mix: np.ndarray, offsets: np.ndarray, coef: np.ndarray, adjust: np.ndarray) -> np.ndarray:
    n = len(values)
    t = np.arange(n, dtype=np.float32)
    phase = np.exp(-t / 256.0)[:, None, None]
    coeff = np.clip(offsets[:, 0][None, None, :] + offsets[:, 1][None, None, :] * phase, -0.35, 0.35)
    short = 0.5 * (values[:, :, :2] + values[:, :, 2:4]) + coeff * (values[:, :, :2] - values[:, :, 2:4])
    first, second = values[:, :, 5:6], values[:, :, 7:8]
    experts = 0.5 * np.concatenate((first + second, first - second), axis=2)
    market = experts.mean(axis=1, keepdims=True)
    relative = experts - market
    factors = np.einsum("ij,tjk->tik", projection, relative)
    q = experts[:, :, :1] + market @ mix[0] + factors @ mix[1] + (relative - factors) @ mix[2]
    medium = short[:, :, 1:2]
    long = 0.5 * (medium + q) + 0.25 * (medium.mean(axis=1, keepdims=True) - q.mean(axis=1, keepdims=True))
    base = np.concatenate((short, long), axis=2).astype(np.float32)
    x_part, x_adj = _opening_calibration_features(base)
    return (base + 0.5 * (x_part @ coef + x_adj @ adjust)).astype(np.float32)


def _fit_opening_subparams(
    sub_days: list[int],
    open_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
    projection: np.ndarray,
):
    gram_off = np.zeros((2, 2, 2), dtype=np.float64)
    rhs_off = np.zeros((2, 2), dtype=np.float64)
    for d in sub_days:
        v = open_by_day[d].astype(np.float64)
        y = y_by_day[d][:, :, :2].astype(np.float64)
        avg = 0.5 * (v[:, :, :2] + v[:, :, 2:4])
        diff = v[:, :, :2] - v[:, :, 2:4]
        ph = np.exp(-np.arange(len(v)) / 256.0)[:, None]
        for k in range(2):
            B = np.column_stack((diff[:, :, k].ravel(), (diff[:, :, k] * ph).ravel()))
            gram_off[k] += B.T @ B
            rhs_off[k] += B.T @ (y[:, :, k] - avg[:, :, k]).ravel()
    offsets = np.zeros((2, 2), dtype=np.float32)
    for k in range(2):
        g = gram_off[k]
        offsets[k] = np.clip(0.5 * np.linalg.solve(g + 0.15 * np.diag(np.diag(g).clip(1e-6)), rhs_off[k]), -0.3, 0.3).astype(np.float32)

    gram_mix = np.zeros((6, 6), dtype=np.float64)
    rhs_mix = np.zeros(6, dtype=np.float64)
    for d in sub_days:
        v = open_by_day[d].astype(np.float64)
        ph = np.exp(-np.arange(len(v)) / 256.0)[:, None, None]
        coeff = np.clip(offsets[:, 0][None, None, :] + offsets[:, 1][None, None, :] * ph, -0.35, 0.35)
        short = 0.5 * (v[:, :, :2] + v[:, :, 2:4]) + coeff * (v[:, :, :2] - v[:, :, 2:4])
        first, second = v[:, :, 5:6], v[:, :, 7:8]
        experts = 0.5 * np.concatenate((first + second, first - second), axis=2)
        market = np.broadcast_to(experts.mean(axis=1, keepdims=True), experts.shape)
        rel = experts - market
        fac = np.einsum("ij,tjk->tik", projection.astype(np.float64), rel)
        rem = rel - fac
        design = np.concatenate((0.25 * market, 0.5 * fac, 0.5 * rem), axis=2).reshape(-1, 6)
        medium = short[:, :, 1]
        q0 = experts[:, :, 0]
        base_long = 0.5 * (medium + q0) + 0.25 * (medium.mean(axis=1, keepdims=True) - q0.mean(axis=1, keepdims=True))
        res = (y_by_day[d][:, :, 2].astype(np.float64) - base_long).ravel()
        gram_mix += design.T @ design
        rhs_mix += design.T @ res
    mix = (0.5 * solve_ridge(gram_mix, rhs_mix, 0.25).clip(-0.6, 0.6)).reshape(3, 2, 1).astype(np.float32)

    gram_cal = np.zeros((42, 42), dtype=np.float64)
    rhs_cal = np.zeros((42, 3), dtype=np.float64)
    for d in sub_days:
        base = _apply_calibrated_open(
            open_by_day[d], projection, mix, offsets, np.zeros((30, 3), np.float32), np.zeros((12, 3), np.float32)
        )
        xp, xa = _opening_calibration_features(base)
        X = np.concatenate((xp, xa), axis=-1).reshape(-1, 42).astype(np.float64)
        R = (y_by_day[d].astype(np.float64) - base.astype(np.float64)).reshape(-1, 3)
        gram_cal += X.T @ X
        rhs_cal += X.T @ R
    w_cal = solve_ridge(gram_cal, rhs_cal, 0.5)
    return offsets, mix, w_cal[:30].astype(np.float32), w_cal[30:].astype(np.float32)


def fit_calibrated_side(
    days: list[int],
    open_by_day: dict[int, np.ndarray],
    side_by_day: dict[int, np.ndarray],
    pred_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
    projection: np.ndarray,
):
    dw = _day_weights(days, y_by_day)
    off_a, mix_a, coef_a, adj_a = _fit_opening_subparams([8, 9, 10, 11], open_by_day, y_by_day, projection)
    off_b, mix_b, coef_b, adj_b = _fit_opening_subparams([8, 9, 10, 11, 12, 13], open_by_day, y_by_day, projection)
    off_c, mix_c, coef_c, adj_c = _fit_opening_subparams([12, 13, 14, 15], open_by_day, y_by_day, projection)
    offsets, mix, coef, adjust = _fit_opening_subparams(days, open_by_day, y_by_day, projection)

    cal_open_by_day = {}
    for d in days:
        if d in (12, 13):
            cal_open_by_day[d] = _apply_calibrated_open(open_by_day[d], projection, mix_a, off_a, coef_a, adj_a)
        elif d in (14, 15):
            cal_open_by_day[d] = _apply_calibrated_open(open_by_day[d], projection, mix_b, off_b, coef_b, adj_b)
        else:
            cal_open_by_day[d] = _apply_calibrated_open(open_by_day[d], projection, mix_c, off_c, coef_c, adj_c)

    rel_s, com_s, x_by_day = {}, {}, {}
    for d in days:
        p = pred_by_day[d]
        ph = np.exp(-np.arange(len(p), dtype=np.float32) / 400.0)[:, None, None]
        d_side = side_by_day[d] - p
        d_open = cal_open_by_day[d] - p
        X = np.concatenate((d_side, d_side * ph, d_open, d_open * ph), axis=-1).astype(np.float64)
        x_by_day[d] = X
        m = X.mean(axis=1, keepdims=True)
        xr = (X - m).reshape(-1, 12)
        xc = m[:, 0, :]
        res = y_by_day[d].astype(np.float64) - p.astype(np.float64)
        rm = res.mean(axis=1)
        rr = (res - rm[:, None, :]).reshape(-1, 3)
        rel_s[d] = (xr.T @ xr, xr.T @ rr)
        com_s[d] = (xc.T @ xc, xc.T @ rm)

    def _fit_col(sub_days, j, reg_r, reg_c):
        wr = solve_ridge(sum(dw[d][j] * rel_s[d][0] for d in sub_days), sum(dw[d][j] * rel_s[d][1][:, j] for d in sub_days), reg_r)
        wc = solve_ridge(sum(dw[d][j] * com_s[d][0] for d in sub_days), sum(dw[d][j] * com_s[d][1][:, j] for d in sub_days), reg_c)
        return wr, wc

    def _delta_col(d, wr, wc, sh):
        X = x_by_day[d]
        m = X.mean(axis=1, keepdims=True)
        return (sh * ((X - m) @ wr + (m @ wc))).astype(np.float32)

    weights = np.zeros((2, 12, 3), dtype=np.float32)
    preds_out = {d: pred_by_day[d].copy() for d in days}
    report = {}
    for j in range(3):
        cache = {}
        cands = []
        for reg_r in (0.05, 0.2, 0.8, 3.0, 12.0):
            reg_c = reg_r * 3.0
            wa = _fit_col([8, 9, 10, 11], j, reg_r, reg_c)
            wb = _fit_col([8, 9, 10, 11, 12, 13], j, reg_r, reg_c)
            cache[(reg_r, reg_c)] = {d: _delta_col(d, *(wa if d in (12, 13) else wb), 1.0) for d in (12, 13, 14, 15)}
            for sh in (0.2, 0.4, 0.6, 0.8, 1.0):
                cands.append((reg_r, reg_c, sh))

        best_cfg, best_g = _select_inner_target(
            pred_by_day,
            y_by_day,
            j,
            cands,
            lambda cfg: {d: cfg[2] * cache[(cfg[0], cfg[1])][d] for d in (12, 13, 14, 15)},
        )
        if best_cfg is not None:
            reg_r, reg_c, sh = best_cfg
            wr, wc = _fit_col(days, j, reg_r, reg_c)
            weights[0, :, j] = (wr * sh).astype(np.float32)
            weights[1, :, j] = (wc * sh).astype(np.float32)
            wa = _fit_col([8, 9, 10, 11], j, reg_r, reg_c)
            wb = _fit_col([8, 9, 10, 11, 12, 13], j, reg_r, reg_c)
            wc_fold = _fit_col([12, 13, 14, 15], j, reg_r, reg_c)
            for d in days:
                pair = wa if d in (12, 13) else (wb if d in (14, 15) else wc_fold)
                preds_out[d][:, :, j] += _delta_col(d, *pair, sh)
            report[f"y{j}"] = {"reg_r": reg_r, "shrink": sh, "inner_gain": best_g}
        else:
            report[f"y{j}"] = {"shrink": 0.0, "inner_gain": 0.0}

    params = {
        "projection": projection.astype(np.float32),
        "mix": mix,
        "offsets": offsets,
        "coef": coef,
        "adjust": adjust,
        "weights": weights,
    }
    return params, cal_open_by_day, preds_out, report


# ---------------------------------------------------------------------------
# Stage 4: Per-target SideLaw readout (law_weights [2, 100, 3])
# ---------------------------------------------------------------------------
def fit_side_law(
    days: list[int],
    law_by_day: dict[int, np.ndarray],
    pred_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
):
    dw = _day_weights(days, y_by_day)
    rel_s, com_s, sig_by_day = {}, {}, {}
    for d in days:
        sig = side_law_design(law_by_day[d], pred_by_day[d]).astype(np.float64)
        sig_by_day[d] = sig
        c = sig.mean(axis=1, keepdims=True)
        xr = (sig - c).reshape(-1, 100)
        xc = c[:, 0, :]
        res = y_by_day[d].astype(np.float64) - pred_by_day[d].astype(np.float64)
        rm = res.mean(axis=1)
        rr = (res - rm[:, None, :]).reshape(-1, 3)
        rel_s[d] = (xr.T @ xr, xr.T @ rr)
        com_s[d] = (xc.T @ xc, xc.T @ rm)

    def _fit_col(sub_days, j, reg_r, reg_c):
        wr = solve_ridge(sum(dw[d][j] * rel_s[d][0] for d in sub_days), sum(dw[d][j] * rel_s[d][1][:, j] for d in sub_days), reg_r)
        wc = solve_ridge(sum(dw[d][j] * com_s[d][0] for d in sub_days), sum(dw[d][j] * com_s[d][1][:, j] for d in sub_days), reg_c)
        return wr, wc

    def _delta_col(d, wr, wc, sh):
        sig = sig_by_day[d]
        c = sig.mean(axis=1, keepdims=True)
        return (sh * ((sig - c) @ wr + (c @ wc))).astype(np.float32)

    law_weights = np.zeros((2, 100, 3), dtype=np.float32)
    preds_out = {d: pred_by_day[d].copy() for d in days}
    report = {}
    for j in range(3):
        cache = {}
        cands = []
        for reg_r in (0.5, 2.0, 8.0, 32.0, 128.0):
            reg_c = reg_r * 4.0
            wa = _fit_col([8, 9, 10, 11], j, reg_r, reg_c)
            wb = _fit_col([8, 9, 10, 11, 12, 13], j, reg_r, reg_c)
            cache[(reg_r, reg_c)] = {d: _delta_col(d, *(wa if d in (12, 13) else wb), 1.0) for d in (12, 13, 14, 15)}
            for sh in (0.2, 0.4, 0.6, 0.8, 1.0):
                cands.append((reg_r, reg_c, sh))

        best_cfg, best_g = _select_inner_target(
            pred_by_day,
            y_by_day,
            j,
            cands,
            lambda cfg: {d: cfg[2] * cache[(cfg[0], cfg[1])][d] for d in (12, 13, 14, 15)},
        )
        if best_cfg is not None:
            reg_r, reg_c, sh = best_cfg
            wr, wc = _fit_col(days, j, reg_r, reg_c)
            law_weights[0, :, j] = (wr * sh).astype(np.float32)
            law_weights[1, :, j] = (wc * sh).astype(np.float32)
            wa = _fit_col([8, 9, 10, 11], j, reg_r, reg_c)
            wb = _fit_col([8, 9, 10, 11, 12, 13], j, reg_r, reg_c)
            wc_fold = _fit_col([12, 13, 14, 15], j, reg_r, reg_c)
            for d in days:
                pair = wa if d in (12, 13) else (wb if d in (14, 15) else wc_fold)
                preds_out[d][:, :, j] += _delta_col(d, *pair, sh)
            report[f"y{j}"] = {"reg_r": reg_r, "shrink": sh, "inner_gain": best_g}
        else:
            report[f"y{j}"] = {"shrink": 0.0, "inner_gain": 0.0}

    return law_weights, preds_out, report


# ---------------------------------------------------------------------------
# Stage 5: MaturedSkill readout for Y3 (skill_weights [2, 64])
# ---------------------------------------------------------------------------
def fit_matured_skill(
    days: list[int],
    dataset,
    p_by_day: dict[int, np.ndarray],
    cal_open_by_day: dict[int, np.ndarray],
    side_by_day: dict[int, np.ndarray],
    pred_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
):
    dw = _day_weights(days, y_by_day)
    rel_s, com_s, feat_by_day = {}, {}, {}
    for d in days:
        raw = dataset.grid(d)
        ms = MaturedSkill()
        n = len(raw)
        rel_all = np.empty((n, 50, 64), dtype=np.float32)
        com_all = np.empty((n, 1, 64), dtype=np.float32)
        r0 = raw[:, :, 0].astype(np.float16).astype(np.float64) - 0.00136
        for t in range(n):
            info = ms.update(r0[t], p_by_day[d][t], cal_open_by_day[d][t], side_by_day[d][t])
            rs, cs = skill_design(*info, pred_by_day[d][t, :, 2])
            rel_all[t] = rs
            com_all[t] = cs
        feat_by_day[d] = (rel_all, com_all)
        res = (y_by_day[d][:, :, 2] - pred_by_day[d][:, :, 2]).astype(np.float64)
        rm = res.mean(axis=1)
        rr = (res - rm[:, None]).ravel()
        xr = rel_all.reshape(-1, 64).astype(np.float64)
        xc = com_all[:, 0, :].astype(np.float64)
        rel_s[d] = (xr.T @ xr, xr.T @ rr)
        com_s[d] = (xc.T @ xc, xc.T @ rm)

    def _fit_sub(sub_days, reg_r, reg_c):
        wr = solve_ridge(sum(dw[d][2] * rel_s[d][0] for d in sub_days), sum(dw[d][2] * rel_s[d][1] for d in sub_days), reg_r)
        wc = solve_ridge(sum(dw[d][2] * com_s[d][0] for d in sub_days), sum(dw[d][2] * com_s[d][1] for d in sub_days), reg_c)
        return wr.astype(np.float32), wc.astype(np.float32)

    def _delta(d, wr, wc, sh):
        rs, cs = feat_by_day[d]
        return (sh * (rs @ wr + cs @ wc)).astype(np.float32)

    cache = {}
    cands = []
    for reg_r in (0.5, 2.0, 8.0, 32.0):
        reg_c = reg_r * 4.0
        wa = _fit_sub([8, 9, 10, 11], reg_r, reg_c)
        wb = _fit_sub([8, 9, 10, 11, 12, 13], reg_r, reg_c)
        cache[(reg_r, reg_c)] = {d: _delta(d, *(wa if d in (12, 13) else wb), 1.0) for d in (12, 13, 14, 15)}
        for sh in (0.15, 0.3, 0.5, 0.75, 1.0):
            cands.append((reg_r, reg_c, sh))

    best_cfg, best_g = _select_inner_target(
        pred_by_day,
        y_by_day,
        2,
        cands,
        lambda cfg: {d: cfg[2] * cache[(cfg[0], cfg[1])][d] for d in (12, 13, 14, 15)},
    )
    preds_out = {d: pred_by_day[d].copy() for d in days}
    if best_cfg is not None:
        reg_r, reg_c, sh = best_cfg
        wr, wc = _fit_sub(days, reg_r, reg_c)
        w = np.stack((wr * sh, wc * sh), axis=0).astype(np.float32)
        wa = _fit_sub([8, 9, 10, 11], reg_r, reg_c)
        wb = _fit_sub([8, 9, 10, 11, 12, 13], reg_r, reg_c)
        wc_fold = _fit_sub([12, 13, 14, 15], reg_r, reg_c)
        for d in days:
            pair = wa if d in (12, 13) else (wb if d in (14, 15) else wc_fold)
            preds_out[d][:, :, 2] += _delta(d, *pair, sh)
        rep = {"reg_r": reg_r, "skill_shrink": sh, "inner_y2_gain": best_g}
    else:
        w = np.zeros((2, 64), dtype=np.float32)
        rep = {"skill_shrink": 0.0, "inner_y2_gain": 0.0}
    return w, preds_out, rep


# ---------------------------------------------------------------------------
# Stage 6: BookCycle (20-tick periodic book response on days 0..15)
# ---------------------------------------------------------------------------
def fit_book_cycle(
    dataset,
    days_roll: list[int],
    pred_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
    train_end: int = 16,
):
    PERIOD = 20
    BOUNDARY = 2401
    RATIO = 0.160943 / 0.272164

    curves = []
    for day in range(min(8, train_end)):
        raw = dataset.grid(day)
        activity = (np.abs(raw[:, :, 0].astype(np.float64) - 0.00136) > 0.022).mean(1)
        ticks = np.arange(len(raw))
        parts = []
        for mask in ((ticks > 200) & (ticks < 2300), (ticks > 2500) & (ticks < 4500)):
            parts.append([activity[mask & (ticks % PERIOD == k)].mean() for k in range(PERIOD)])
        curves.append(parts)
    am, pm = np.mean(curves, axis=0)
    choices = np.arange(-3, 4)
    shift = int(choices[np.argmax([np.corrcoef(am, np.roll(pm, -s))[0, 1] for s in choices])])

    def _phase(t):
        return (t - (t >= BOUNDARY) * shift) % PERIOD

    def _features(raw, t):
        def f(k):
            return np.arcsinh(raw[:, :, k].astype(np.float32))
        r = raw[:, :, 0].astype(np.float32) - 0.00136
        x = np.tanh(
            np.stack(
                (f(0), f(11), f(14), f(21), f(26) - f(38), f(41) - f(42), f(50) - f(51), f(54) - f(55), f(77) - f(78)),
                axis=-1,
            )
        )
        def average(a, w):
            acc = np.concatenate((np.zeros_like(a[:1], dtype=np.float64), a.cumsum(0, dtype=np.float64)))
            end_i = t + 1
            left_i = (end_i - w).clip(0)
            return ((acc[end_i] - acc[left_i]) / (end_i - left_i).reshape((-1,) + (1,) * (a.ndim - 1))).astype(np.float32)
        rv = np.sqrt(0.25 + average(r * r, 80))
        small = x[:, :, [0, 1, 5, 7, 8]]
        now = x[t]
        slow = average(small, 40)
        b = np.concatenate(
            (
                now,
                average(small, 6) - slow,
                slow,
                np.tanh(average(r, 20) * 4.0 / rv)[:, :, None],
                now[:, :, [1, 4, 5, 7, 8]] * np.tanh(np.log(rv))[:, :, None],
            ),
            axis=2,
        )
        return np.column_stack((np.ones(len(t)), b.mean(1))), b - b.mean(1, keepdims=True)

    def _stats(day):
        raw = dataset.grid(day)
        ticks = np.arange(day % 3, len(raw) - 60, 3)
        y = dataset.labels(day)[ticks].astype(np.float64)
        y[:, :, 2] -= RATIO * y[:, :, 1]
        m = y.mean(1)
        cyc = _phase(ticks)
        out = []
        for x, outcome in zip(_features(raw, ticks), (m, y - m[:, None])):
            rows = []
            for k in range(PERIOD):
                mask = cyc == k
                a = x[mask].reshape(-1, x.shape[-1]).astype(np.float64)
                b = outcome[mask].reshape(-1, 3)
                rows.append((a.T @ a / max(len(a), 1), a.T @ b / max(len(a), 1)))
            out.append(tuple(np.stack(c) for c in zip(*rows)))
        return out

    def _weights(history):
        both = []
        for side in zip(*history):
            gram, rhs = (np.mean(v, axis=0) for v in zip(*side))
            g, r = gram.mean(0), rhs.mean(0)
            reg = 0.4 * np.diag(g.diagonal().clip(0.002)) + 0.001 * np.eye(len(g))
            pooled = np.linalg.solve(g + reg, r)
            residual = rhs - gram @ pooled
            def smooth(x):
                return sum(c * np.roll(x, d_s, axis=0) for d_s, c in ((-2, 0.1), (-1, 0.2), (0, 0.4), (1, 0.2), (2, 0.1)))
            w = np.linalg.solve(smooth(gram) + g + reg, smooth(residual))
            both.append((w - w.mean(0)).astype(np.float64))
        return both

    all_stats = [_stats(d) for d in range(train_end)]

    def _eval_cycle(d, wm, ws):
        raw = dataset.grid(d)
        bc = BookCycle(shift, wm, ws)
        out = np.empty((len(raw), 50, 3), dtype=np.float32)
        for t in range(len(raw)):
            out[t] = bc.predict(raw[t], t)
        return out

    wm_8, ws_8 = _weights(all_stats[:8])
    wm_12, ws_12 = _weights(all_stats[:12])
    wm_14, ws_14 = _weights(all_stats[:14])
    delta_oof = {}
    for d in (8, 9, 10, 11):
        delta_oof[d] = _eval_cycle(d, wm_8, ws_8)
    for d in (12, 13):
        delta_oof[d] = _eval_cycle(d, wm_12, ws_12)
    for d in (14, 15):
        delta_oof[d] = _eval_cycle(d, wm_14, ws_14)

    scales = np.zeros(3, dtype=np.float64)
    for j in range(3):
        best_cfg, _ = _select_inner_target(
            pred_by_day,
            y_by_day,
            j,
            [(s,) for s in (0.5, 1.0)],
            lambda cfg: {d: cfg[0] * delta_oof[d][:, :, j] for d in (12, 13, 14, 15)},
        )
        scales[j] = float(best_cfg[0]) if best_cfg is not None else 0.0

    wm, ws = _weights(all_stats)
    wm = wm * scales[None, None, :]
    ws = ws * scales[None, None, :]
    preds_out = {d: (pred_by_day[d] + delta_oof[d] * scales[None, None, :]).astype(np.float32) for d in days_roll}
    return shift, wm, ws, preds_out, {"cycle_shift": shift, "target_scales": scales.tolist()}


# ---------------------------------------------------------------------------
# Stage 7: PeerSettlement for Y3 (settlement_maps [3, 50, 50])
# ---------------------------------------------------------------------------
def fit_peer_settlement(
    days: list[int],
    dataset,
    cal_open_by_day: dict[int, np.ndarray],
    side_by_day: dict[int, np.ndarray],
    pred_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
    settlement_rate: float,
    settlement_coeff: np.ndarray,
    missing_row: np.ndarray,
):
    filt_by_day = {}
    cov_by_day = {}
    for d in days:
        raw = dataset.grid(d)
        q_med = 0.5 * (cal_open_by_day[d][:, :, 1] + side_by_day[d][:, :, 1])
        st = Settlement(settlement_rate, settlement_coeff, missing_row)
        n = len(raw)
        filt = np.empty((n, 3, 50), dtype=np.float64)
        for t in range(n):
            filt[t] = st.update(raw[t], q_med[t], t)[..., 0]
        filt_by_day[d] = filt
        f_sub = filt[::4]
        cov_by_day[d] = np.stack([f_sub[:, h].T @ f_sub[:, h] / len(f_sub) for h in range(3)], axis=0)

    def _fit_maps(sub_days):
        cov = np.mean([cov_by_day[d] for d in sub_days], axis=0)
        maps = np.empty_like(cov)
        for h in range(3):
            g = cov[h]
            prec = np.linalg.inv(g + 0.65 * np.diag(g.diagonal().clip(1e-6)))
            w = -prec / prec.diagonal()[None, :]
            np.fill_diagonal(w, 0.0)
            maps[h] = w - (1.0 - np.eye(50)) * w.sum(0) / 49.0
        return maps

    def _opt_size(sub_days, maps):
        num, den = 0.0, 0.0
        for d in sub_days:
            s = peer_signal(filt_by_day[d], maps)
            r = y_by_day[d][:, :, 2].astype(np.float64) - pred_by_day[d][:, :, 2].astype(np.float64)
            r = r - r.mean(axis=1, keepdims=True)
            num += float((s * r).sum())
            den += float((s * s).sum())
        return num / max(den, 1e-12)

    maps_a = _fit_maps([8, 9, 10, 11])
    maps_b = _fit_maps([8, 9, 10, 11, 12, 13])
    maps_c = _fit_maps([12, 13, 14, 15])
    size_a = _opt_size([8, 9, 10, 11], maps_a)
    size_b = _opt_size([8, 9, 10, 11, 12, 13], maps_b)
    size_c = _opt_size([12, 13, 14, 15], maps_c)

    raw_sig = {}
    for d in (12, 13):
        raw_sig[d] = size_a * peer_signal(filt_by_day[d], maps_a)
    for d in (14, 15):
        raw_sig[d] = size_b * peer_signal(filt_by_day[d], maps_b)
    for d in (8, 9, 10, 11):
        raw_sig[d] = size_c * peer_signal(filt_by_day[d], maps_c)

    best_cfg, best_g = _select_inner_target(
        pred_by_day,
        y_by_day,
        2,
        [(sh,) for sh in (0.2, 0.4, 0.6, 0.8, 1.0)],
        lambda cfg: {d: cfg[0] * raw_sig[d] for d in (12, 13, 14, 15)},
    )
    best_sh = float(best_cfg[0]) if best_cfg is not None else 0.0

    maps_full = _fit_maps(days)
    size_full = _opt_size(days, maps_full) * best_sh
    final_maps = (maps_full * size_full).astype(np.float64)
    preds_out = {}
    for d in days:
        q = pred_by_day[d].copy()
        if best_sh > 0:
            q[:, :, 2] += best_sh * raw_sig[d]
        preds_out[d] = q
    return final_maps, preds_out, {"settlement_shrink": best_sh, "settlement_size": float(size_full), "inner_y2_gain": best_g}


# ---------------------------------------------------------------------------
# Stage 8: Per-target PartialCurve with inner-OOF sign-consistent column screening
# ---------------------------------------------------------------------------
def _screen_columns(stats_by_day: dict[int, tuple[np.ndarray, np.ndarray]], j: int) -> np.ndarray:
    """Keep columns whose univariate correlation with target j residual has consistent sign in both halves."""
    r1 = sum(stats_by_day[d][1][:, j] for d in (8, 9, 10, 11))
    r2 = sum(stats_by_day[d][1][:, j] for d in (12, 13, 14, 15))
    return (r1 * r2) > 0


def fit_partial_curve_readout(
    days: list[int],
    dataset,
    pred_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
):
    """Per-target screened fit of pc_market, pc_relative, pc_extra_market, pc_extra_relative."""
    dw = _day_weights(days, y_by_day)
    m_stats, r_stats, feat_cache = {}, {}, {}
    for d in days:
        raw = dataset.grid(d).astype(np.float32, copy=False)
        pred = pred_by_day[d].astype(np.float64, copy=False)
        y = y_by_day[d].astype(np.float64, copy=False)
        pc = PartialCurve()
        n = len(raw)
        mf_all = np.empty((n, 20), dtype=np.float64)
        rf_all = np.empty((n, 50, 20), dtype=np.float64)
        em_all = np.empty((n, 50, 1), dtype=np.float64)
        er_all = np.empty((n, 50, 7), dtype=np.float64)
        for t in range(n):
            mf, rf = pc.features(raw[t], pred[t])
            em, er = pc.extra_features()
            mf_all[t] = mf
            rf_all[t] = rf
            em_all[t] = em
            er_all[t] = er
        feat_cache[d] = (mf_all, rf_all, em_all, er_all)

        res = y - pred
        res_m = res.mean(axis=1)
        res_r = (res - res_m[:, None, :]).reshape(-1, 3)
        m_stats[d] = (mf_all.T @ mf_all, mf_all.T @ res_m)
        rf2 = rf_all.reshape(-1, 20)
        r_stats[d] = (rf2.T @ rf2, rf2.T @ res_r)

    wm_full = np.zeros((20, 3), dtype=np.float64)
    wr_full = np.zeros((20, 3), dtype=np.float64)
    wem_full = np.zeros((1, 3), dtype=np.float64)
    wer_full = np.zeros((7, 3), dtype=np.float64)
    mid_preds = {d: pred_by_day[d].copy() for d in days}
    report = {"per_target": {}}

    for j in range(3):
        # 8a. Screened market 20-dim curve
        def _fit_masked(stats_dict, sub_days, mask, reg):
            cols = np.flatnonzero(mask)
            w = np.zeros(len(mask), dtype=np.float64)
            if len(cols) == 0:
                return w
            g = sum(dw[d][j] * stats_dict[d][0] for d in sub_days)[np.ix_(cols, cols)]
            r = sum(dw[d][j] * stats_dict[d][1][:, j] for d in sub_days)[cols]
            w[cols] = solve_ridge(g, r, reg)
            return w

        # Inner-fold safe screening: screen using 8..11 for fold A (12..13) and 8..13 for fold B (14..15)
        mask_ma = (sum(m_stats[d][1][:, j] for d in (8, 9)) * sum(m_stats[d][1][:, j] for d in (10, 11))) > 0
        mask_mb = (sum(m_stats[d][1][:, j] for d in (8, 9, 10)) * sum(m_stats[d][1][:, j] for d in (11, 12, 13))) > 0
        mask_m_full = _screen_columns(m_stats, j)

        m_cache, m_cands = {}, []
        for reg in (0.005, 0.02, 0.1, 0.5, 2.0, 10.0):
            wa = _fit_masked(m_stats, [8, 9, 10, 11], mask_ma, reg)
            wb = _fit_masked(m_stats, [8, 9, 10, 11, 12, 13], mask_mb, reg)
            m_cache[reg] = {
                d: np.broadcast_to((feat_cache[d][0] @ (wa if d in (12, 13) else wb))[:, None], (len(feat_cache[d][0]), 50))
                for d in (12, 13, 14, 15)
            }
            for sc in (0.2, 0.4, 0.65, 0.9, 1.2):
                m_cands.append((reg, sc))
        best_m, gain_m = _select_inner_target(
            mid_preds,
            y_by_day,
            j,
            m_cands,
            lambda cfg: {d: cfg[1] * m_cache[cfg[0]][d] for d in (12, 13, 14, 15)},
        )
        if best_m is not None:
            reg, sc = best_m
            wm_full[:, j] = _fit_masked(m_stats, days, mask_m_full, reg) * sc
            wa = _fit_masked(m_stats, [8, 9, 10, 11], mask_ma, reg)
            wb = _fit_masked(m_stats, [8, 9, 10, 11, 12, 13], mask_mb, reg)
            wc = _fit_masked(m_stats, [12, 13, 14, 15], mask_m_full, reg)
            for d in days:
                w_use = wa if d in (12, 13) else (wb if d in (14, 15) else wc)
                mid_preds[d][:, :, j] += (sc * (feat_cache[d][0] @ w_use)[:, None]).astype(np.float32)

        # 8b. Screened relative 20-dim curve
        mask_ra = (sum(r_stats[d][1][:, j] for d in (8, 9)) * sum(r_stats[d][1][:, j] for d in (10, 11))) > 0
        mask_rb = (sum(r_stats[d][1][:, j] for d in (8, 9, 10)) * sum(r_stats[d][1][:, j] for d in (11, 12, 13))) > 0
        mask_r_full = _screen_columns(r_stats, j)

        r_cache, r_cands = {}, []
        for reg in (0.005, 0.02, 0.1, 0.5, 2.0, 10.0):
            wa = _fit_masked(r_stats, [8, 9, 10, 11], mask_ra, reg)
            wb = _fit_masked(r_stats, [8, 9, 10, 11, 12, 13], mask_rb, reg)
            r_cache[reg] = {
                d: (feat_cache[d][1] @ (wa if d in (12, 13) else wb))
                for d in (12, 13, 14, 15)
            }
            for sc in (0.2, 0.4, 0.65, 0.9, 1.2):
                r_cands.append((reg, sc))
        best_r, gain_r = _select_inner_target(
            mid_preds,
            y_by_day,
            j,
            r_cands,
            lambda cfg: {d: cfg[1] * r_cache[cfg[0]][d] for d in (12, 13, 14, 15)},
        )
        if best_r is not None:
            reg, sc = best_r
            wr_full[:, j] = _fit_masked(r_stats, days, mask_r_full, reg) * sc
            wa = _fit_masked(r_stats, [8, 9, 10, 11], mask_ra, reg)
            wb = _fit_masked(r_stats, [8, 9, 10, 11, 12, 13], mask_rb, reg)
            wc = _fit_masked(r_stats, [12, 13, 14, 15], mask_r_full, reg)
            for d in days:
                w_use = wa if d in (12, 13) else (wb if d in (14, 15) else wc)
                mid_preds[d][:, :, j] += (sc * (feat_cache[d][1] @ w_use)).astype(np.float32)

        # 8c. Screened extra causal price-state interactions (1 market + 7 relative)
        ex_stats = {}
        for d in days:
            _, _, em, er = feat_cache[d]
            ex = np.concatenate((em, er), axis=-1).reshape(-1, 8)
            tgt = (y_by_day[d][:, :, j].astype(np.float64) - mid_preds[d][:, :, j].astype(np.float64)).ravel()
            ex_stats[d] = (ex.T @ ex, (ex.T @ tgt)[:, None])

        def _fit_ex(sub_days, mask, reg):
            cols = np.flatnonzero(mask)
            w = np.zeros(8, dtype=np.float64)
            if len(cols) == 0:
                return w
            g = sum(dw[d][j] * ex_stats[d][0] for d in sub_days)[np.ix_(cols, cols)]
            r = sum(dw[d][j] * ex_stats[d][1][:, 0] for d in sub_days)[cols]
            w[cols] = solve_ridge(g, r, reg)
            return w

        mask_ea = (sum(ex_stats[d][1][:, 0] for d in (8, 9)) * sum(ex_stats[d][1][:, 0] for d in (10, 11))) > 0
        mask_eb = (sum(ex_stats[d][1][:, 0] for d in (8, 9, 10)) * sum(ex_stats[d][1][:, 0] for d in (11, 12, 13))) > 0
        mask_e_full = (sum(ex_stats[d][1][:, 0] for d in (8, 9, 10, 11)) * sum(ex_stats[d][1][:, 0] for d in (12, 13, 14, 15))) > 0

        ex_cache, ex_cands = {}, []
        for reg in (0.02, 0.1, 0.5, 2.0, 10.0):
            wa = _fit_ex([8, 9, 10, 11], mask_ea, reg)
            wb = _fit_ex([8, 9, 10, 11, 12, 13], mask_eb, reg)
            ex_cache[reg] = {
                d: (np.concatenate((feat_cache[d][2], feat_cache[d][3]), axis=-1) @ (wa if d in (12, 13) else wb))
                for d in (12, 13, 14, 15)
            }
            for sc in (0.2, 0.4, 0.65, 0.9, 1.2):
                ex_cands.append((reg, sc))
        best_ex, gain_ex = _select_inner_target(
            mid_preds,
            y_by_day,
            j,
            ex_cands,
            lambda cfg: {d: cfg[1] * ex_cache[cfg[0]][d] for d in (12, 13, 14, 15)},
        )
        if best_ex is not None:
            reg, sc = best_ex
            w_ex = _fit_ex(days, mask_e_full, reg) * sc
            wem_full[:, j] = w_ex[:1]
            wer_full[:, j] = w_ex[1:]

        report["per_target"][f"y{j}"] = {
            "market": {"cfg": best_m, "inner_gain": gain_m, "cols": int(mask_m_full.sum())},
            "relative": {"cfg": best_r, "inner_gain": gain_r, "cols": int(mask_r_full.sum())},
            "extra": {"cfg": best_ex, "inner_gain": gain_ex, "cols": int(mask_e_full.sum())},
        }

    report.update(
        {
            "partial_scale": 1.0,
            "market_nonzero": int(np.count_nonzero(wm_full)),
            "relative_nonzero": int(np.count_nonzero(wr_full)),
            "extra_market": wem_full.tolist(),
            "extra_relative": wer_full.tolist(),
        }
    )
    return wm_full, wr_full, 1.0, wem_full, wer_full, report
