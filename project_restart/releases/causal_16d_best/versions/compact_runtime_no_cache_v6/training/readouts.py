"""Strictly in-memory 4-fold 16-day CV readout and residual-stage fitting on training days 0-15."""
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
CV_BLOCKS = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (8, 9, 10, 11),
    (12, 13, 14, 15),
)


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
    """Inverse-variance day-balancing weights per target so volatile days do not dominate OLS."""
    vars_all = np.stack([y_by_day[d].astype(np.float64).var(axis=(0, 1)) for d in days], axis=0)
    med = np.median(vars_all, axis=0)
    w = np.clip(med[None, :] / np.maximum(vars_all, 1e-6), 0.4, 2.5)
    w /= w.mean(axis=0, keepdims=True)
    return {d: w[i] for i, d in enumerate(days)}


def _select_cv_target(
    base_val: dict[int, np.ndarray],
    y_val: dict[int, np.ndarray],
    j: int,
    candidates: list[tuple],
    eval_fn,
    min_pos_folds: int = 3,
    max_fold_dip: float = 3.5e-4,
):
    """Select best candidate for target j using 4-fold day-block CV across all 16 training days."""
    all_days = [d for blk in CV_BLOCKS for d in blk]
    base_folds = [
        corr_single([base_val[d][:, :, j] for d in blk], [y_val[d][:, :, j] for d in blk])
        for blk in CV_BLOCKS
    ]
    base_all = corr_single([base_val[d][:, :, j] for d in all_days], [y_val[d][:, :, j] for d in all_days])
    best_cfg = None
    best_gain = 1e-5
    best_folds = [0.0, 0.0, 0.0, 0.0]
    for cfg in candidates:
        delta = eval_fn(cfg)
        fg = []
        for idx, blk in enumerate(CV_BLOCKS):
            c_blk = corr_single([base_val[d][:, :, j] + delta[d] for d in blk], [y_val[d][:, :, j] for d in blk])
            fg.append(c_blk - base_folds[idx])
        c_all = corr_single(
            [base_val[d][:, :, j] + delta[d] for d in all_days],
            [y_val[d][:, :, j] for d in all_days],
        )
        gall = c_all - base_all
        n_pos = sum(1 for g in fg if g > 0.0)
        if gall > best_gain and n_pos >= min_pos_folds and min(fg) > -max_fold_dip:
            best_gain = gall
            best_cfg = cfg
            best_folds = fg
    return best_cfg, best_gain, best_folds


def build_base_fields(
    raw: np.ndarray,
    p_event: np.ndarray,
    p_phase: np.ndarray,
    p_pressure: np.ndarray,
    p_bars: np.ndarray,
    p_evattn: np.ndarray,
    p_seq: np.ndarray,
    p_side: np.ndarray,
    p_open: np.ndarray,
    graph: np.ndarray,
) -> np.ndarray:
    """Exact batch equivalent of JointExperts.features -> [T, 50, 244]."""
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
        phase_features(p_evattn, p_event, graph, ticks),
        phase_features(p_seq, p_event, graph, ticks),
        phase_features(p_side, p_event, graph, ticks),
        opening_features(p_open, graph, ticks),
    ]
    return np.concatenate(parts, axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# Stage 0: Low-dimensional 8-expert 4-fold OOF consensus teacher (100% raw data)
# ---------------------------------------------------------------------------
def build_oof_consensus_teacher(
    days: list[int],
    p_event_by_day: dict[int, np.ndarray],
    p_phase_by_day: dict[int, np.ndarray],
    p_pressure_by_day: dict[int, np.ndarray],
    p_bars_by_day: dict[int, np.ndarray],
    p_evattn_by_day: dict[int, np.ndarray],
    p_seq_by_day: dict[int, np.ndarray],
    p_side_by_day: dict[int, np.ndarray],
    p_open_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
) -> tuple[dict[int, np.ndarray], dict]:
    """Fit a low-variance 8-expert consensus strictly out-of-sample across all 16 training days."""
    dw = _day_weights(days, y_by_day)
    x_by_day = {}
    rel_stats, com_stats = {}, {}
    dim_x = 7 * 3 + 8
    for d in days:
        X = np.concatenate(
            (
                p_event_by_day[d],
                p_phase_by_day[d],
                p_pressure_by_day[d],
                p_bars_by_day[d],
                p_evattn_by_day[d],
                p_seq_by_day[d],
                p_side_by_day[d],
                p_open_by_day[d],
            ),
            axis=-1,
        ).astype(np.float64)
        x_by_day[d] = X
        m = X.mean(axis=1, keepdims=True)
        xr = (X - m).reshape(-1, dim_x)
        xc = m[:, 0, :]
        y = y_by_day[d].astype(np.float64)
        ym = y.mean(axis=1)
        yr = (y - ym[:, None, :]).reshape(-1, 3)
        rel_stats[d] = (xr.T @ xr, xr.T @ yr)
        com_stats[d] = (xc.T @ xc, xc.T @ ym)

    def _fit_sub(sub_days, reg_r=0.15, reg_c=0.8):
        wr = np.zeros((dim_x, 3), dtype=np.float64)
        wc = np.zeros((dim_x, 3), dtype=np.float64)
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

    teacher_oof = {}
    for blk in CV_BLOCKS:
        train_d = [d for d in days if d not in blk]
        wr, wc = _fit_sub(train_d)
        for d in blk:
            teacher_oof[d] = _apply(d, wr, wc)

    c = pooled_corr([teacher_oof[d] for d in days], [y_by_day[d] for d in days])
    return teacher_oof, {"oof_16d_corr": c.tolist(), "oof_16d_score": weighted_score(c)}


# ---------------------------------------------------------------------------
# Stage 1: Day-balanced, self-distilled per-target linear readout (244 dims)
# ---------------------------------------------------------------------------
def fit_linear_readout(
    days: list[int],
    get_feats,
    p_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
    teacher_by_day: dict[int, np.ndarray] | None = None,
):
    dw = _day_weights(days, y_by_day)

    # Precompute day Gram matrices + RHS in a single pass (peak RAM: only 1 day of 244-dim feats at a time!)
    rel_gram, rel_rhs_y, rel_rhs_t = {}, {}, {}
    com_gram, com_rhs_y, com_rhs_t = {}, {}, {}
    d_dim = 0
    for d in days:
        f = get_feats(d).astype(np.float64)
        d_dim = f.shape[-1]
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
    alpha_grid = (0.0, 0.25, 0.5, 0.7, 0.85) if teacher_by_day is not None else (0.0,)

    # Note: we can evaluate EVERY ridge candidate's exact 16-day OOF Pearson correlation directly from
    # precomputed day-level Gram/RHS matrices WITHOUT touching the 244-dim feature tensors again!
    # For any day d and weight vector w:
    #   pred_rel = p_rel + f_rel @ w  =>  E[pred_rel^2], E[pred_rel * y_rel], E[pred_rel]
    # are exact closed-form quadratic forms of (rel_gram[d], rel_rhs_y[d], f_rel^T p_rel, p_rel, y_rel)!
    # Even simpler & exact: compute exact scalar sufficient stats for p and y once, plus f^T p!
    rel_fp, com_fp = {}, {}
    rel_py_stats, com_py_stats = {}, {}
    for d in days:
        f = get_feats(d).astype(np.float64)
        avg = f.mean(axis=1, keepdims=True)
        rel = (f - avg).reshape(-1, d_dim)
        com = avg[:, 0, :]
        p = p_by_day[d].astype(np.float64)
        pm = p.mean(axis=1)
        pr = (p - pm[:, None, :]).reshape(-1, 3)
        y = y_by_day[d].astype(np.float64)
        ym = y.mean(axis=1)
        yr = (y - ym[:, None, :]).reshape(-1, 3)
        rel_fp[d] = rel.T @ pr  # [D, 3]
        com_fp[d] = com.T @ pm  # [D, 3]
        rel_py_stats[d] = (len(pr), pr.sum(0), yr.sum(0), (pr * pr).sum(0), (yr * yr).sum(0), (pr * yr).sum(0), rel.sum(0))
        com_py_stats[d] = (len(pm), pm.sum(0), ym.sum(0), (pm * pm).sum(0), (ym * ym).sum(0), (pm * ym).sum(0), com.sum(0))

    def _fast_oof_corr(weights_by_blk, j, gram_d, rhs_y_d, fp_d, py_stats):
        # Exact pooled Pearson correlation across all 16 days using closed-form quadratic statistics!
        n_tot = 0.0
        sp = sy = spp = syy = spy = 0.0
        for blk_idx, blk in enumerate(CV_BLOCKS):
            w = weights_by_blk[blk_idx].astype(np.float64)
            for d in blk:
                nd, s_p0, s_y0, s_pp0, s_yy0, s_py0, s_f = py_stats[d]
                G = gram_d[d]
                # rhs_y_d = F^T (y - p) => F^T y = rhs_y_d + F^T p
                fp = fp_d[d][:, j]
                fy = rhs_y_d[d][:, j] + fp
                fw = float(s_f @ w)
                wGw = float(w @ (G @ w))
                wfp = float(w @ fp)
                wfy = float(w @ fy)
                n_tot += nd
                sp += float(s_p0[j]) + fw
                sy += float(s_y0[j])
                spp += float(s_pp0[j]) + 2.0 * wfp + wGw
                syy += float(s_yy0[j])
                spy += float(s_py0[j]) + wfy
        vp = max(spp - sp * sp / n_tot, 1e-12)
        vy = max(syy - sy * sy / n_tot, 1e-12)
        return float((spy - sp * sy / n_tot) / np.sqrt(vp * vy))

    best_w_rel_blk = {}
    best_w_com_blk = {}
    for j in range(3):
        # 1a. Select relative ridge via exact 4-fold 16-day CV against true raw y
        best_cr, best_hr = -1e9, (0.04, 4.0, 0.0)
        for alpha_t in alpha_grid:
            for mult_r in (1.0, 4.0, 16.0):
                for reg_r in (0.005, 0.015, 0.04, 0.12, 0.4, 1.5):
                    wb = [_fit_rel_col([d for d in days if d not in blk], j, reg_r, mult_r, alpha_t) for blk in CV_BLOCKS]
                    sc = _fast_oof_corr(wb, j, rel_gram, rel_rhs_y, rel_fp, rel_py_stats)
                    if sc > best_cr:
                        best_cr = sc
                        best_hr = (reg_r, mult_r, alpha_t)

        # 1b. Select market (common) ridge via exact 4-fold 16-day CV against true raw y
        best_cc, best_hc = -1e9, (0.2, 16.0, 0.0)
        for alpha_t in alpha_grid:
            for mult_c in (1.0, 4.0, 16.0, 64.0):
                for reg_c in (0.02, 0.06, 0.2, 0.7, 2.5, 10.0):
                    wb = [_fit_com_col([d for d in days if d not in blk], j, reg_c, mult_c, alpha_t) for blk in CV_BLOCKS]
                    sc = _fast_oof_corr(wb, j, com_gram, com_rhs_y, com_fp, com_py_stats)
                    if sc > best_cc:
                        best_cc = sc
                        best_hc = (reg_c, mult_c, alpha_t)

        reg_r, mult_r, alpha_r = best_hr
        reg_c, mult_c, alpha_c = best_hc
        best_w_rel_blk[j] = [_fit_rel_col([d for d in days if d not in blk], j, reg_r, mult_r, alpha_r) for blk in CV_BLOCKS]
        best_w_com_blk[j] = [_fit_com_col([d for d in days if d not in blk], j, reg_c, mult_c, alpha_c) for blk in CV_BLOCKS]
        chosen[f"y{j}"] = {
            "reg_r": reg_r, "mult_r": mult_r, "alpha_r": alpha_r,
            "reg_c": reg_c, "mult_c": mult_c, "alpha_c": alpha_c,
            "cv_rel": best_cr, "cv_mkt": best_cc,
        }

    # Single pass over 16 days to materialize OOF (rel, com) parts for all 3 targets simultaneously!
    parts_val = {j: {} for j in range(3)}
    for blk_idx, blk in enumerate(CV_BLOCKS):
        W_r = np.stack([best_w_rel_blk[j][blk_idx] for j in range(3)], axis=1)  # [D, 3]
        W_c = np.stack([best_w_com_blk[j][blk_idx] for j in range(3)], axis=1)  # [D, 3]
        for d in blk:
            f = get_feats(d)
            avg = f.mean(axis=1, keepdims=True)
            dr = ((f - avg) @ W_r).astype(np.float32)
            dc = (avg @ W_c).astype(np.float32)
            for j in range(3):
                parts_val[j][d] = (p_by_day[d][:, :, j], dr[:, :, j], dc[:, :, j])

    for j in range(3):
        best_tot, best_scales = -1e9, (1.0, 1.0)
        yv_tot = [y_by_day[d][:, :, j] for d in days]
        for sr in (0.85, 0.95, 1.05, 1.15, 1.25):
            for sc_m in (0.8, 0.95, 1.05, 1.15, 1.3):
                pv_tot = [parts_val[j][d][0] + sr * parts_val[j][d][1] + sc_m * parts_val[j][d][2] for d in days]
                val = corr_single(pv_tot, yv_tot)
                if val > best_tot:
                    best_tot = val
                    best_scales = (sr, sc_m)
        sr, sc_m = best_scales
        info = chosen[f"y{j}"]
        wr_full[:, j] = (_fit_rel_col(days, j, info["reg_r"], info["mult_r"], info["alpha_r"]) * sr).astype(np.float32)
        wc_full[:, j] = (_fit_com_col(days, j, info["reg_c"], info["mult_c"], info["alpha_c"]) * sc_m).astype(np.float32)
        for d in days:
            oof_preds[d][:, :, j] = (parts_val[j][d][0] + sr * parts_val[j][d][1] + sc_m * parts_val[j][d][2]).astype(np.float32)
        info.update({"scale_r": sr, "scale_c": sc_m, "cv_corr": best_tot})

    cv_corr = pooled_corr([oof_preds[d] for d in days], [y_by_day[d] for d in days])
    chosen["cv_16d_corr"] = cv_corr.tolist()
    chosen["cv_16d_score"] = weighted_score(cv_corr)
    return wr_full, wc_full, oof_preds, chosen


# ---------------------------------------------------------------------------
# Stage 2: 4-fold 16-day oblivious depth-5 GBDT for Y3 residual (200 trees)
# ---------------------------------------------------------------------------
def _fit_oblivious_gbdt(
    z_list: list[np.ndarray],
    y_list: list[np.ndarray],
    count: int = 200,
    depth: int = 5,
    lr: float = 0.025,
    l2: float = 1600.0,
    huber_clip: float = 2.5,
    n_bins: int = 15,
    seed: int = 910,
    device: torch.device | None = None,
):
    """Memory-lean GPU oblivious GBDT: bins float16 chunks directly to uint8 (zero full float32 GPU copy)."""
    if device is None:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    n_rows = sum(len(a) for a in z_list)
    n_feat = z_list[0].shape[1]

    # Sample ~24k rows across days for quantile borders without concatenating full matrix
    per_day = max(1, 24000 // len(z_list))
    sample_blocks = [
        a[rng.choice(len(a), size=min(len(a), per_day), replace=False)].astype(np.float32)
        for a in z_list
    ]
    qs = np.linspace(0.06, 0.94, n_bins)
    borders_pool = np.quantile(np.concatenate(sample_blocks, axis=0), qs, axis=0).astype(np.float32)
    del sample_blocks

    # Stream each day chunk into compact uint8 x_bins on GPU (~100 MiB instead of >1 GiB!)
    x_bins = torch.empty((n_rows, n_feat), dtype=torch.uint8, device=device)
    b_t = torch.from_numpy(borders_pool).to(device)
    row_off = 0
    for a in z_list:
        m_a = len(a)
        for r0 in range(0, m_a, 16384):
            r1 = min(r0 + 16384, m_a)
            chunk = torch.from_numpy(a[r0:r1].astype(np.float32)).to(device)
            for f0 in range(0, n_feat, 32):
                f1 = min(f0 + 32, n_feat)
                xb = (chunk[:, f0:f1, None] > b_t[:, f0:f1].T[None, :, :]).sum(dim=-1, dtype=torch.uint8)
                x_bins[row_off + r0 : row_off + r1, f0:f1] = xb
            del chunk
        row_off += m_a
    del b_t

    y_np = np.concatenate(y_list, axis=0).astype(np.float32)
    y_t = torch.from_numpy(y_np).to(device)
    del y_np
    bias = float(y_t.clamp(-huber_clip, huber_clip).mean().item())
    residual = y_t - bias
    del y_t

    tree_features = np.zeros((count, depth), dtype=np.int64)
    tree_borders = np.zeros((count, depth), dtype=np.float32)
    tree_leaves = np.zeros((count, 2 ** depth), dtype=np.float64)
    n_cand = min(48, n_feat)

    for m in range(count):
        row_mask = torch.from_numpy(rng.random(n_rows) < 0.72).to(device)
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
            # Exact equivalence: x[:, best_f] > borders_pool[best_b, best_f]  <=>  x_bins[:, best_f] > best_b
            go_right_sub = (xb_sub[:, best_f] > best_b).long()
            leaf_id = leaf_id | (go_right_sub << d_lvl)
            go_right_full = (x_bins[:, best_f] > best_b).long()
            full_leaf_id = full_leaf_id | (go_right_full << d_lvl)

        n_total_leaves = 1 << depth
        leaf_g = torch.zeros(n_total_leaves, device=device).scatter_add_(0, leaf_id, g_sub)
        leaf_c = torch.zeros(n_total_leaves, device=device).scatter_add_(0, leaf_id, torch.ones_like(g_sub))
        leaves = (lr * leaf_g / (leaf_c + l2)).clamp(-0.15, 0.15)
        tree_leaves[m] = leaves.detach().cpu().numpy().astype(np.float64)
        residual = residual - leaves[full_leaf_id]

    del residual, x_bins
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return tree_features, tree_borders, tree_leaves, bias


def fit_y3_trees(
    days: list[int],
    get_feats,
    p_by_day: dict[int, np.ndarray],
    pred_by_day: dict[int, np.ndarray],
    y_by_day: dict[int, np.ndarray],
    projectors: np.ndarray,
    device: torch.device,
    teacher_by_day: dict[int, np.ndarray] | None = None,
    count: int = 200,
    depth: int = 5,
):
    # Store subsampled tree inputs as float16 (stride=7 across 16 days -> ~530k rows, ~310 MiB total!)
    z_by_day = {}
    res_raw_by_day = {}
    res_mix_by_day = {}
    for d in days:
        fd = get_feats(d)
        t = np.arange((d * 3) % 7, len(p_by_day[d]), 7)
        z = tree_inputs(fd[t], p_by_day[d][t], pred_by_day[d][t], projectors)
        z_by_day[d] = z.reshape(-1, z.shape[-1]).astype(np.float16)
        del fd, z
        yr = y_by_day[d][t, :, 2]
        res_raw_by_day[d] = (yr - pred_by_day[d][t, :, 2]).reshape(-1).astype(np.float32)
        if teacher_by_day is not None:
            tm = 0.65 * yr + 0.35 * teacher_by_day[d][t, :, 2]
            res_mix_by_day[d] = (tm - pred_by_day[d][t, :, 2]).reshape(-1).astype(np.float32)
        else:
            res_mix_by_day[d] = res_raw_by_day[d]

    def _fit_on(sub_days, use_mix: bool, l2: float):
        src = res_mix_by_day if use_mix else res_raw_by_day
        return _fit_oblivious_gbdt([z_by_day[d] for d in sub_days], [src[d] for d in sub_days], count=count, depth=depth, l2=l2, device=device)

    def _eval_day(d, tables):
        fd = get_feats(d)
        n = len(p_by_day[d])
        out = np.empty((n, 50), dtype=np.float32)
        for i in range(0, n, 256):
            sl = slice(i, min(i + 256, n))
            z = tree_inputs(fd[sl], p_by_day[d][sl], pred_by_day[d][sl], projectors)
            out[sl] = tree_predict(tables, z.reshape(-1, z.shape[-1])).reshape(-1, 50)
        return out

    cache = {}
    cands = []
    for use_mix in (False, True) if teacher_by_day is not None else (False,):
        for l2 in (1600.0,):
            oof_d = {}
            for blk in CV_BLOCKS:
                tr_d = [d for d in days if d not in blk]
                f_b, b_b, l_b, bi_b = _fit_on(tr_d, use_mix, l2)
                for d in blk:
                    oof_d[d] = _eval_day(d, (f_b, b_b, l_b, 1.0, bi_b))
            cache[(use_mix, l2)] = oof_d
            for sc in (0.15, 0.3, 0.5, 0.75, 1.0):
                cands.append((use_mix, l2, sc))

    best_cfg, best_gain, best_folds = _select_cv_target(
        pred_by_day,
        y_by_day,
        2,
        cands,
        lambda cfg: {d: cfg[2] * cache[(cfg[0], cfg[1])][d] for d in days},
    )
    preds_out = {d: pred_by_day[d].copy() for d in days}
    if best_cfg is not None:
        use_mix, l2, best_scale = best_cfg
        tf, tb, tl, tbias = _fit_on(days, use_mix, l2)
        tables = (tf, tb, tl, float(best_scale), float(tbias * best_scale))
        raw_delta = cache[(use_mix, l2)]
        for d in days:
            preds_out[d][:, :, 2] += best_scale * raw_delta[d]
        rep = {"use_mix": use_mix, "l2": l2, "tree_scale": float(best_scale), "cv_y2_gain": best_gain, "fold_gains": best_folds}
    else:
        tf, tb, tl, tbias = _fit_on(days, False, 1600.0)
        tables = (tf, tb, tl, 0.0, 0.0)
        rep = {"tree_scale": 0.0, "cv_y2_gain": 0.0, "fold_gains": best_folds}
    return tables, preds_out, rep


# ---------------------------------------------------------------------------
# Stage 3: CalibratedSide (4-fold 16-day OOF opening cal + per-target refine)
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


def _fit_opening_subparams(sub_days: list[int], open_by_day: dict[int, np.ndarray], y_by_day: dict[int, np.ndarray], projection: np.ndarray):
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
    cal_open_by_day = {}
    for blk in CV_BLOCKS:
        tr_d = [d for d in days if d not in blk]
        off_f, mix_f, coef_f, adj_f = _fit_opening_subparams(tr_d, open_by_day, y_by_day, projection)
        for d in blk:
            cal_open_by_day[d] = _apply_calibrated_open(open_by_day[d], projection, mix_f, off_f, coef_f, adj_f)
    offsets, mix, coef, adjust = _fit_opening_subparams(days, open_by_day, y_by_day, projection)

    rel_s, com_s, x_by_day = {}, {}, {}
    for d in days:
        p = pred_by_day[d]
        ph = np.exp(-np.arange(len(p), dtype=np.float32) / 400.0)[:, None, None]
        d_side = side_by_day[d] - p
        d_open = cal_open_by_day[d] - p
        X = np.concatenate((d_side, d_side * ph, d_open, d_open * ph), axis=-1).astype(np.float64)
        x_by_day[d] = X.astype(np.float32)
        m = X.mean(axis=1, keepdims=True)
        xr = (X - m).reshape(-1, 12)
        xc = m[:, 0, :]
        res = y_by_day[d].astype(np.float64) - p.astype(np.float64)
        rm = res.mean(axis=1)
        rr = (res - rm[:, None, :]).reshape(-1, 3)
        rel_s[d] = (xr.T @ xr, xr.T @ rr)
        com_s[d] = (xc.T @ xc, xc.T @ rm)
        del X, xr, xc

    def _fit_col(sub_days, j, reg_r, reg_c):
        wr = solve_ridge(sum(dw[d][j] * rel_s[d][0] for d in sub_days), sum(dw[d][j] * rel_s[d][1][:, j] for d in sub_days), reg_r)
        wc = solve_ridge(sum(dw[d][j] * com_s[d][0] for d in sub_days), sum(dw[d][j] * com_s[d][1][:, j] for d in sub_days), reg_c)
        return wr, wc

    def _delta_col(d, wr, wc, sh):
        X = x_by_day[d].astype(np.float64)
        m = X.mean(axis=1, keepdims=True)
        return (sh * ((X - m) @ wr + (m @ wc))).astype(np.float32)

    weights = np.zeros((2, 12, 3), dtype=np.float32)
    preds_out = {d: pred_by_day[d].copy() for d in days}
    report = {}
    for j in range(3):
        cache, cands = {}, []
        for reg_r in (0.05, 0.2, 0.8, 3.0, 12.0):
            reg_c = reg_r * 3.0
            oof_d = {}
            for blk in CV_BLOCKS:
                tr_d = [d for d in days if d not in blk]
                w_pair = _fit_col(tr_d, j, reg_r, reg_c)
                for d in blk:
                    oof_d[d] = _delta_col(d, *w_pair, 1.0)
            cache[(reg_r, reg_c)] = oof_d
            for sh in (0.2, 0.4, 0.6, 0.8, 1.0):
                cands.append((reg_r, reg_c, sh))

        best_cfg, best_g, fg = _select_cv_target(
            pred_by_day, y_by_day, j, cands, lambda cfg: {d: cfg[2] * cache[(cfg[0], cfg[1])][d] for d in days}
        )
        if best_cfg is not None:
            reg_r, reg_c, sh = best_cfg
            wr, wc = _fit_col(days, j, reg_r, reg_c)
            weights[0, :, j] = (wr * sh).astype(np.float32)
            weights[1, :, j] = (wc * sh).astype(np.float32)
            for d in days:
                preds_out[d][:, :, j] += sh * cache[(reg_r, reg_c)][d]
            report[f"y{j}"] = {"reg_r": reg_r, "shrink": sh, "cv_gain": best_g, "fold_gains": fg}
        else:
            report[f"y{j}"] = {"shrink": 0.0, "cv_gain": 0.0}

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
# Stage 4: Per-target SideLaw readout (4-fold 16-day CV)
# ---------------------------------------------------------------------------
def fit_side_law(days: list[int], law_by_day: dict[int, np.ndarray], pred_by_day: dict[int, np.ndarray], y_by_day: dict[int, np.ndarray]):
    dw = _day_weights(days, y_by_day)
    rel_s, com_s, sig_by_day = {}, {}, {}
    for d in days:
        sig = side_law_design(law_by_day[d].astype(np.float32), pred_by_day[d]).astype(np.float64)
        sig_by_day[d] = sig.astype(np.float16)
        c = sig.mean(axis=1, keepdims=True)
        xr = (sig - c).reshape(-1, 100)
        xc = c[:, 0, :]
        res = y_by_day[d].astype(np.float64) - pred_by_day[d].astype(np.float64)
        rm = res.mean(axis=1)
        rr = (res - rm[:, None, :]).reshape(-1, 3)
        rel_s[d] = (xr.T @ xr, xr.T @ rr)
        com_s[d] = (xc.T @ xc, xc.T @ rm)
        del sig, xr, xc

    def _fit_col(sub_days, j, reg_r, reg_c):
        wr = solve_ridge(sum(dw[d][j] * rel_s[d][0] for d in sub_days), sum(dw[d][j] * rel_s[d][1][:, j] for d in sub_days), reg_r)
        wc = solve_ridge(sum(dw[d][j] * com_s[d][0] for d in sub_days), sum(dw[d][j] * com_s[d][1][:, j] for d in sub_days), reg_c)
        return wr, wc

    def _delta_col(d, wr, wc, sh):
        sig = sig_by_day[d].astype(np.float32)
        c = sig.mean(axis=1, keepdims=True)
        return (sh * ((sig - c) @ wr.astype(np.float32) + (c @ wc.astype(np.float32)))).astype(np.float32)

    law_weights = np.zeros((2, 100, 3), dtype=np.float32)
    preds_out = {d: pred_by_day[d].copy() for d in days}
    report = {}
    for j in range(3):
        cache, cands = {}, []
        for reg_r in (0.5, 2.0, 8.0, 32.0, 128.0):
            reg_c = reg_r * 4.0
            oof_d = {}
            for blk in CV_BLOCKS:
                tr_d = [d for d in days if d not in blk]
                w_pair = _fit_col(tr_d, j, reg_r, reg_c)
                for d in blk:
                    oof_d[d] = _delta_col(d, *w_pair, 1.0)
            cache[(reg_r, reg_c)] = oof_d
            for sh in (0.2, 0.4, 0.6, 0.8, 1.0):
                cands.append((reg_r, reg_c, sh))

        best_cfg, best_g, fg = _select_cv_target(
            pred_by_day, y_by_day, j, cands, lambda cfg: {d: cfg[2] * cache[(cfg[0], cfg[1])][d] for d in days}
        )
        if best_cfg is not None:
            reg_r, reg_c, sh = best_cfg
            wr, wc = _fit_col(days, j, reg_r, reg_c)
            law_weights[0, :, j] = (wr * sh).astype(np.float32)
            law_weights[1, :, j] = (wc * sh).astype(np.float32)
            for d in days:
                preds_out[d][:, :, j] += sh * cache[(reg_r, reg_c)][d]
            report[f"y{j}"] = {"reg_r": reg_r, "shrink": sh, "cv_gain": best_g, "fold_gains": fg}
        else:
            report[f"y{j}"] = {"shrink": 0.0, "cv_gain": 0.0}

    return law_weights, preds_out, report


# ---------------------------------------------------------------------------
# Stage 5: MaturedSkill readout for Y3 (4-fold 16-day CV)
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
        feat_by_day[d] = (rel_all.astype(np.float16), com_all.astype(np.float16))
        res = (y_by_day[d][:, :, 2] - pred_by_day[d][:, :, 2]).astype(np.float64)
        rm = res.mean(axis=1)
        rr = (res - rm[:, None]).ravel()
        xr = rel_all.reshape(-1, 64).astype(np.float64)
        xc = com_all[:, 0, :].astype(np.float64)
        rel_s[d] = (xr.T @ xr, xr.T @ rr)
        com_s[d] = (xc.T @ xc, xc.T @ rm)
        del rel_all, com_all, xr, xc

    def _fit_sub(sub_days, reg_r, reg_c):
        wr = solve_ridge(sum(dw[d][2] * rel_s[d][0] for d in sub_days), sum(dw[d][2] * rel_s[d][1] for d in sub_days), reg_r)
        wc = solve_ridge(sum(dw[d][2] * com_s[d][0] for d in sub_days), sum(dw[d][2] * com_s[d][1] for d in sub_days), reg_c)
        return wr.astype(np.float32), wc.astype(np.float32)

    def _delta(d, wr, wc, sh):
        rs, cs = feat_by_day[d]
        return (sh * (rs.astype(np.float32) @ wr + cs.astype(np.float32) @ wc)).astype(np.float32)

    cache, cands = {}, []
    for reg_r in (0.5, 2.0, 8.0, 32.0):
        reg_c = reg_r * 4.0
        oof_d = {}
        for blk in CV_BLOCKS:
            tr_d = [d for d in days if d not in blk]
            w_pair = _fit_sub(tr_d, reg_r, reg_c)
            for d in blk:
                oof_d[d] = _delta(d, *w_pair, 1.0)
        cache[(reg_r, reg_c)] = oof_d
        for sh in (0.15, 0.3, 0.5, 0.75, 1.0):
            cands.append((reg_r, reg_c, sh))

    best_cfg, best_g, fg = _select_cv_target(
        pred_by_day, y_by_day, 2, cands, lambda cfg: {d: cfg[2] * cache[(cfg[0], cfg[1])][d] for d in days}
    )
    preds_out = {d: pred_by_day[d].copy() for d in days}
    if best_cfg is not None:
        reg_r, reg_c, sh = best_cfg
        wr, wc = _fit_sub(days, reg_r, reg_c)
        w = np.stack((wr * sh, wc * sh), axis=0).astype(np.float32)
        for d in days:
            preds_out[d][:, :, 2] += sh * cache[(reg_r, reg_c)][d]
        rep = {"reg_r": reg_r, "skill_shrink": sh, "cv_y2_gain": best_g, "fold_gains": fg}
    else:
        w = np.zeros((2, 64), dtype=np.float32)
        rep = {"skill_shrink": 0.0, "cv_y2_gain": 0.0}
    return w, preds_out, rep


# ---------------------------------------------------------------------------
# Stage 6: BookCycle (20-tick periodic book response, 4-fold 16-day CV)
# ---------------------------------------------------------------------------
def fit_book_cycle(dataset, days: list[int], pred_by_day: dict[int, np.ndarray], y_by_day: dict[int, np.ndarray]):
    PERIOD = 20
    BOUNDARY = 2401
    RATIO = 0.160943 / 0.272164

    curves = []
    for day in days[:8]:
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

    all_stats = {d: _stats(d) for d in days}

    def _eval_cycle(d, wm, ws):
        raw = dataset.grid(d)
        bc = BookCycle(shift, wm, ws)
        out = np.empty((len(raw), 50, 3), dtype=np.float32)
        for t in range(len(raw)):
            out[t] = bc.predict(raw[t], t)
        return out

    delta_oof = {}
    for blk in CV_BLOCKS:
        tr_d = [d for d in days if d not in blk]
        wm_f, ws_f = _weights([all_stats[d] for d in tr_d])
        for d in blk:
            delta_oof[d] = _eval_cycle(d, wm_f, ws_f)

    scales = np.zeros(3, dtype=np.float64)
    gains = {}
    for j in range(3):
        best_cfg, best_g, fg = _select_cv_target(
            pred_by_day, y_by_day, j, [(s,) for s in (0.35, 0.65, 1.0)], lambda cfg: {d: cfg[0] * delta_oof[d][:, :, j] for d in days}
        )
        scales[j] = float(best_cfg[0]) if best_cfg is not None else 0.0
        gains[f"y{j}"] = {"scale": scales[j], "cv_gain": best_g}

    wm, ws = _weights([all_stats[d] for d in days])
    wm = wm * scales[None, None, :]
    ws = ws * scales[None, None, :]
    preds_out = {d: (pred_by_day[d] + delta_oof[d] * scales[None, None, :]).astype(np.float32) for d in days}
    return shift, wm, ws, preds_out, {"cycle_shift": shift, "target_scales": scales.tolist(), "gains": gains}


# ---------------------------------------------------------------------------
# Stage 7: PeerSettlement for Y3 (4-fold 16-day CV)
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

    raw_sig = {}
    for blk in CV_BLOCKS:
        tr_d = [d for d in days if d not in blk]
        mp = _fit_maps(tr_d)
        sz = _opt_size(tr_d, mp)
        for d in blk:
            raw_sig[d] = sz * peer_signal(filt_by_day[d], mp)

    best_cfg, best_g, fg = _select_cv_target(
        pred_by_day, y_by_day, 2, [(sh,) for sh in (0.2, 0.4, 0.6, 0.8, 1.0)], lambda cfg: {d: cfg[0] * raw_sig[d] for d in days}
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
    return final_maps, preds_out, {"settlement_shrink": best_sh, "settlement_size": float(size_full), "cv_y2_gain": best_g, "fold_gains": fg}


# ---------------------------------------------------------------------------
# Stage 8: Per-target PartialCurve with 4-fold 16-day CV screening
# ---------------------------------------------------------------------------
def _screen_in_train(stats_by_day: dict[int, tuple[np.ndarray, np.ndarray]], sub_days: list[int], j: int) -> np.ndarray:
    """Keep columns whose univariate correlation with target j residual agrees in sign across halves of sub_days."""
    half = len(sub_days) // 2
    r1 = sum(stats_by_day[d][1][:, j] for d in sub_days[:half])
    r2 = sum(stats_by_day[d][1][:, j] for d in sub_days[half:])
    return (r1 * r2) > 0


def fit_partial_curve_readout(days: list[int], dataset, pred_by_day: dict[int, np.ndarray], y_by_day: dict[int, np.ndarray]):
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
        feat_cache[d] = (
            mf_all.astype(np.float32),
            rf_all.astype(np.float32),
            em_all.astype(np.float32),
            er_all.astype(np.float32),
        )

        res = y - pred
        res_m = res.mean(axis=1)
        res_r = (res - res_m[:, None, :]).reshape(-1, 3)
        m_stats[d] = (mf_all.T @ mf_all, mf_all.T @ res_m)
        rf2 = rf_all.reshape(-1, 20)
        r_stats[d] = (rf2.T @ rf2, rf2.T @ res_r)
        del mf_all, rf_all, em_all, er_all, rf2

    wm_full = np.zeros((20, 3), dtype=np.float64)
    wr_full = np.zeros((20, 3), dtype=np.float64)
    wem_full = np.zeros((1, 3), dtype=np.float64)
    wer_full = np.zeros((7, 3), dtype=np.float64)
    mid_preds = {d: pred_by_day[d].copy() for d in days}
    report = {"per_target": {}}

    for j in range(3):
        def _fit_masked(stats_dict, sub_days, mask, reg):
            cols = np.flatnonzero(mask)
            w = np.zeros(len(mask), dtype=np.float64)
            if len(cols) == 0:
                return w
            g = sum(dw[d][j] * stats_dict[d][0] for d in sub_days)[np.ix_(cols, cols)]
            r = sum(dw[d][j] * stats_dict[d][1][:, j] for d in sub_days)[cols]
            w[cols] = solve_ridge(g, r, reg)
            return w

        # 8a. Market 20-dim curve
        m_cache, m_cands = {}, []
        for reg in (0.01, 0.05, 0.2, 1.0, 5.0):
            oof_d = {}
            for blk in CV_BLOCKS:
                tr_d = [d for d in days if d not in blk]
                mask = _screen_in_train(m_stats, tr_d, j)
                w = _fit_masked(m_stats, tr_d, mask, reg)
                for d in blk:
                    oof_d[d] = np.broadcast_to((feat_cache[d][0] @ w)[:, None], (len(feat_cache[d][0]), 50))
            m_cache[reg] = oof_d
            for sc in (0.25, 0.5, 0.8, 1.0):
                m_cands.append((reg, sc))
        best_m, gain_m, _ = _select_cv_target(
            mid_preds, y_by_day, j, m_cands, lambda cfg: {d: cfg[1] * m_cache[cfg[0]][d] for d in days}
        )
        mask_m_full = _screen_in_train(m_stats, days, j)
        if best_m is not None:
            reg, sc = best_m
            wm_full[:, j] = _fit_masked(m_stats, days, mask_m_full, reg) * sc
            for d in days:
                mid_preds[d][:, :, j] += (sc * m_cache[reg][d]).astype(np.float32)

        # 8b. Relative 20-dim curve
        r_cache, r_cands = {}, []
        for reg in (0.01, 0.05, 0.2, 1.0, 5.0):
            oof_d = {}
            for blk in CV_BLOCKS:
                tr_d = [d for d in days if d not in blk]
                mask = _screen_in_train(r_stats, tr_d, j)
                w = _fit_masked(r_stats, tr_d, mask, reg)
                for d in blk:
                    oof_d[d] = feat_cache[d][1] @ w
            r_cache[reg] = oof_d
            for sc in (0.25, 0.5, 0.8, 1.0):
                r_cands.append((reg, sc))
        best_r, gain_r, _ = _select_cv_target(
            mid_preds, y_by_day, j, r_cands, lambda cfg: {d: cfg[1] * r_cache[cfg[0]][d] for d in days}
        )
        mask_r_full = _screen_in_train(r_stats, days, j)
        if best_r is not None:
            reg, sc = best_r
            wr_full[:, j] = _fit_masked(r_stats, days, mask_r_full, reg) * sc
            for d in days:
                mid_preds[d][:, :, j] += (sc * r_cache[reg][d]).astype(np.float32)

        # 8c. Extra causal price-state interactions (1 market + 7 relative)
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

        ex_cache, ex_cands = {}, []
        for reg in (0.02, 0.1, 0.5, 2.0, 10.0):
            oof_d = {}
            for blk in CV_BLOCKS:
                tr_d = [d for d in days if d not in blk]
                mask = _screen_in_train(ex_stats, tr_d, 0)
                w = _fit_ex(tr_d, mask, reg)
                for d in blk:
                    oof_d[d] = np.concatenate((feat_cache[d][2], feat_cache[d][3]), axis=-1) @ w
            ex_cache[reg] = oof_d
            for sc in (0.25, 0.5, 0.8, 1.0):
                ex_cands.append((reg, sc))
        best_ex, gain_ex, _ = _select_cv_target(
            mid_preds, y_by_day, j, ex_cands, lambda cfg: {d: cfg[1] * ex_cache[cfg[0]][d] for d in days}
        )
        mask_e_full = _screen_in_train(ex_stats, days, 0)
        if best_ex is not None:
            reg, sc = best_ex
            w_ex = _fit_ex(days, mask_e_full, reg) * sc
            wem_full[:, j] = w_ex[:1]
            wer_full[:, j] = w_ex[1:]
            for d in days:
                mid_preds[d][:, :, j] += (sc * ex_cache[reg][d]).astype(np.float32)

        report["per_target"][f"y{j}"] = {
            "market": {"cfg": best_m, "cv_gain": gain_m, "cols": int(mask_m_full.sum())},
            "relative": {"cfg": best_r, "cv_gain": gain_r, "cols": int(mask_r_full.sum())},
            "extra": {"cfg": best_ex, "cv_gain": gain_ex, "cols": int(mask_e_full.sum())},
        }

    final_c = pooled_corr([mid_preds[d] for d in days], [y_by_day[d] for d in days])
    report.update(
        {
            "partial_scale": 1.0,
            "market_nonzero": int(np.count_nonzero(wm_full)),
            "relative_nonzero": int(np.count_nonzero(wr_full)),
            "extra_market": wem_full.tolist(),
            "extra_relative": wer_full.tolist(),
            "final_16d_cv_corr": final_c.tolist(),
            "final_16d_cv_score": weighted_score(final_c),
        }
    )
    return wm_full, wr_full, 1.0, wem_full, wer_full, report
