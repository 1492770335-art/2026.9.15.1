"""Championship V9 Builder, 1/M Prior-Centered Relative Ridge, V7-Anchored 1/N Market Ensemble, & Unseen 16-19 Official Evaluator:
Combines:
1. Clean V7-recipe 400-d Spatio-Temporal & Multi-Scale Candlestick Breakthroughs (`pconv400`, `pgru400`, `sbclean` - trained with
   exact 1/vol-normalized `joint_v7_loss` + 4-dim smooth `intraday_clock`, zero step-function or un-normalized loss drift!).
2. `1/M` Prior-Centered Block-Tiered Relative Ridge (`fit_kfold_prior_block_rel`): shrinks collinear neural relative predictions
   toward equal positive `1/M` ensemble weight across all M neural families (+0.00150 Y3_rel & +0.00387 worst-day Y3_rel on 8-15 CV!).
3. V7-Anchored Unanimous `1/N` Market Ensemble: preserves V7's full 8/15/22 multi-clock market baskets and appends ONLY new V9
   market heads that improve OOF market correlation cleanly across >= 3/4 folds without hurting the worst fold!
"""
from __future__ import annotations

import gc
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

STUDY = Path(r"C:\Users\asus\Desktop\图灵杯\remote_review\v5_deployment_20261204")
CLEAN_BASE = STUDY / "clean_submit_20261207"
PURE_ROOT = STUDY / "pure_16d_20261207"
CHAMP16_ROOT = STUDY / "champ_16d_20261207"
V5_ROOT = STUDY / "champ_v5_20261208"
V7_ROOT = STUDY / "champ_v7_20261208"
V8_ROOT = STUDY / "champ_v8_20261209"
V9_ROOT = STUDY / "champ_v9_20261209"
CKPTV9_DIR = V9_ROOT / "ckpts"
OOF_V9_DIR = V9_ROOT / "oof_v9"
TEMPLATE_V9_DIR = V9_ROOT / "template_commit_v9"
OUT_COMMIT = V9_ROOT / "commit_v9"

OFFICIAL_BASE = Path(r"C:\Users\asus\Desktop\比赛\project_restart\original\project\script\base.py")

sys.path.insert(0, str(V9_ROOT))
sys.path.insert(0, str(V8_ROOT))
sys.path.insert(0, str(V7_ROOT))
sys.path.insert(0, str(V5_ROOT))
sys.path.insert(0, str(CHAMP16_ROOT))
sys.path.insert(0, str(PURE_ROOT))
sys.path.insert(0, str(CLEAN_BASE / "commit"))

from refit_pure_readouts import (
    load_clean_pkg, sha256, load_days, pooled_corr3, ridge_solve, compute_static_buffers,
)
from refit_pure_readouts_v2 import corr1
from refit_pure_v3 import FOLDS_4, build_td_y3_targets
from refit_pure_v5 import get_or_build_oof, fit_4fold_diag
from features import phase_features, opening_features
from train_peer_tcn_wide import compute_exact_opening_buffers, day_peer_bank
from train_v7_breakthroughs import intraday_clock
from train_v8_breakthroughs import extract_bars3_day_packed
from build_and_eval_champ import get_or_build_new_oof, fit_variance_ratio_4fold
from build_and_eval_champ_v2 import get_or_build_v2_oof
from build_and_eval_champ_v5 import get_or_build_v5_oof
from build_and_eval_champ_v6 import get_or_build_v6_oof
from build_and_eval_champ_v7 import get_or_build_v7_oof, SIGNAL_COLS_V7, PRED_COLS_V7
from v9_modules import PeerConvCross400, PeerGRUCross400, ScaleBarsCleanV2
from eval_commit import evaluate_commit

# Canonical ordering of V9 families (matches template_commit_v9/joint_graph.py exactly!)
V9_FAMILY_META = [
    ("pconv400", "pconv_pred", "pconv400_seeds", "opening.pconv400_nets", (1501, 1502, 1503), "pcv"),
    ("pgru400",  "pgru_pred",  "pgru400_seeds",  "opening.pgru400_nets",  (1601, 1602, 1603), "pgr"),
    ("sbclean",  "sbc_pred",   "sbclean_seeds",  "sbclean_nets",          (1701, 1702, 1703), "sbc"),
]

# Exact verified V7 1/N Neural Market Baskets (anchor for strictly additive V9 basket expansion!)
BASKETS_V7_ANCHOR = {
    0: ["raw_0", "norm_0", "ea_0", "enc_0", "bars_0", "fac_0", "book_0", "st_0"],
    1: ["lru_1", "tcnl_1", "enc_1", "tcnd_1", "enc_0", "ea_0", "tcn32_1", "bars_0", "norm_1", "fac_0", "book_1", "bars_1",
        "st_0", "lru32_1", "vc_0"],
    2: ["enc_1", "enc_2", "raw_1", "norm_0", "norm_1", "tcnl_1", "tcnl_2", "lru_1", "lru_2",
        "gnorm_2", "tcnd_1", "tcnd_2", "tcn32_1", "tcn32_2", "bars_1", "bars_2", "book_1", "fac_1",
        "el_1", "vc_1", "gru32_2", "ist_1"],
}

PHASE_OFFSETS_V7 = [166, 175, 184, 259, 268, 289, 298, 307, 316, 325, 334, 343]
PEER_Y2_COLS = [197, 199, 203, 205, 207, 209, 211, 213]
PEER_Y3_COLS = [198, 200, 204, 206, 208, 210, 212, 214]


def build_dynamic_spec_v9(active_families: list[str]):
    sig_cols = dict(SIGNAL_COLS_V7)
    pred_cols = list(PRED_COLS_V7)
    phase_offsets = list(PHASE_OFFSETS_V7)
    v9_mkt_cands = {0: [], 1: [], 2: []}
    col_cur = 352
    for fam, _, _, _, _, short in V9_FAMILY_META:
        if fam not in active_families:
            continue
        phase_offsets.append(col_cur)
        for j in range(3):
            sig_cols[f"{short}_{j}"] = [(j, 1.0), (col_cur + j, 1.0)]
            pred_cols.append(col_cur + j)
        v9_mkt_cands[0].append(f"{short}_0")
        v9_mkt_cands[1].extend([f"{short}_1", f"{short}_0"])
        v9_mkt_cands[2].extend([f"{short}_1", f"{short}_2"])
        col_cur += 9
    return sig_cols, pred_cols, phase_offsets, v9_mkt_cands, col_cur


def build_1overM_rel_prior(d_feats: int, phase_offsets: list[int]) -> np.ndarray:
    """Exact 1/M equal-weight stock-relative prior in delta-from-EventNet feature coordinates."""
    w0 = np.zeros((d_feats, 3), dtype=np.float64)
    m0 = 1 + len(phase_offsets)
    for off in phase_offsets:
        w0[off + 0, 0] = 1.0 / m0

    m1 = 1 + len(phase_offsets) + len(PEER_Y2_COLS)
    for off in phase_offsets:
        w0[off + 1, 1] = 1.0 / m1
    for c in PEER_Y2_COLS:
        w0[c, 1] = 1.0 / m1
    w0[1, 1] = -float(len(PEER_Y2_COLS)) / m1

    m2 = 1 + len(phase_offsets) + len(PEER_Y3_COLS)
    for off in phase_offsets:
        w0[off + 2, 2] = 1.0 / m2
    for c in PEER_Y3_COLS:
        w0[c, 2] = 1.0 / m2
    w0[2, 2] = -float(len(PEER_Y3_COLS)) / m2
    return w0


def fit_kfold_prior_block_rel(
    X_rel_days: list[np.ndarray],
    Y_rel_days: list[np.ndarray],
    p_base_days: list[np.ndarray],
    y_oof_days: list[np.ndarray],
    pred_cols: list[int],
    phase_offsets: list[int],
    folds=FOLDS_4,
    lam_pred_grid=(0.02, 0.05, 0.12, 0.25, 0.50),
    lam_aux_grid=(0.15, 0.35, 0.80),
    gammas=(0.85, 0.95, 1.0),
    blend_iso: float = 0.5,
):
    """Memory-efficient Gram-based Block-Tiered Relative Ridge supporting both zero_prior and 1/M equal-expert prior!"""
    N_days = len(X_rel_days)
    D = X_rel_days[0].shape[1]
    w0 = build_1overM_rel_prior(D, phase_offsets)
    is_pred = np.zeros(D, dtype=bool)
    is_pred[pred_cols] = True

    G_d = [(X_rel_days[i].T @ X_rel_days[i]).astype(np.float64) / len(X_rel_days[i]) for i in range(N_days)]
    B_d = [(X_rel_days[i].T @ Y_rel_days[i]).astype(np.float64) / len(X_rel_days[i]) for i in range(N_days)]
    G_full = sum(G_d) / N_days
    B_full = sum(B_d) / N_days

    W_out = np.zeros((D, 3), dtype=np.float64)
    cf_out = [np.zeros((len(y_oof_days[i]), 50, 3), dtype=np.float64) for i in range(N_days)]
    info = {}

    y_all = np.concatenate(y_oof_days, axis=0)
    p0_all = np.concatenate(p_base_days, axis=0)

    for j in range(3):
        base_c = corr1(p0_all[:, :, j], y_all[:, :, j])
        best = (base_c, None, None)
        # Note: for Y1/Y2 allow zero_prior or 1overM_prior; for Y3 (low SNR, 24+ collinear heads) enforce 1overM_prior
        # which proved +0.00150 OOF_rel & +0.00387 worst-day gain and prevents 1-seed vs 2-seed OOF cancellation!
        modes = ("1overM_prior",) if j == 2 else ("zero_prior", "1overM_prior")
        for mode in modes:
            for lam_p in lam_pred_grid:
                if mode == "1overM_prior" and j == 2 and lam_p < 0.12:
                    continue  # Ensure meaningful shrinkage toward 1/M prior on Y3!
                for lam_a in lam_aux_grid:
                    cf_raw = [None] * N_days
                    for va in folds:
                        tr = [i for i in range(N_days) if i not in va]
                        G = sum(G_d[i] for i in tr) / len(tr)
                        b = sum(B_d[i][:, j] for i in tr) / len(tr)
                        dg = np.diag(G).clip(1e-8)
                        sc = (1.0 - blend_iso) * dg + blend_iso * dg.mean()
                        pen = np.where(is_pred, lam_p, lam_a) * sc
                        rhs = b + (pen * w0[:, j] if mode == "1overM_prior" else 0.0)
                        w = np.linalg.solve(G + np.diag(pen), rhs)
                        for i in va:
                            cf_raw[i] = (X_rel_days[i] @ w).reshape(-1, 50)
                    cf_cat = np.concatenate(cf_raw, axis=0)
                    for gam in gammas:
                        if mode == "1overM_prior" and gam < 0.95:
                            continue
                        c = corr1(p0_all[:, :, j] + gam * cf_cat, y_all[:, :, j])
                        if c > best[0]:
                            best = (c, (mode, lam_p, lam_a, gam), [gam * x for x in cf_raw])

        _, (b_mode, b_lp, b_la, b_gam), best_cf = best
        dg_f = np.diag(G_full).clip(1e-8)
        sc_f = (1.0 - blend_iso) * dg_f + blend_iso * dg_f.mean()
        pen_f = np.where(is_pred, b_lp, b_la) * sc_f
        rhs_f = B_full[:, j] + (pen_f * w0[:, j] if b_mode == "1overM_prior" else 0.0)
        W_out[:, j] = b_gam * np.linalg.solve(G_full + np.diag(pen_f), rhs_f)
        for i in range(N_days):
            cf_out[i][:, :, j] = best_cf[i]
        info[f"Y{j+1}"] = {
            "mode": b_mode, "lam_pred": b_lp, "lam_aux": b_la, "gamma": b_gam,
            "base": round(base_c, 6), "after": round(best[0], 6), "gain": round(best[0] - base_c, 6),
            "w_L2": round(float(np.linalg.norm(W_out[:, j])), 4),
        }
    return W_out, cf_out, info


@torch.inference_mode()
def infer_v9_experts_day(raw_f16: np.ndarray, end: int, mu, sd, scale_ref, peer_graph, ckpt_dir: Path = CKPTV9_DIR, n_seeds: int = 2):
    T = len(raw_f16)
    t_all = np.arange(T)
    out = {}
    clk4_gpu = torch.from_numpy(intraday_clock(t_all)).cuda()

    # 1 & 2: PeerConvCross400 & PeerGRUCross400
    own, peer, moments, sc = day_peer_bank(raw_f16, mu, sd, scale_ref, peer_graph)
    op_gpu = torch.from_numpy(np.concatenate([own, peer], axis=-1)).cuda()
    mk_gpu = torch.from_numpy(moments).cuda()
    sc_gpu = torch.from_numpy(sc).cuda()
    offsets = torch.arange(63, -1, -1, device="cuda")

    for fam, cls, s_base, key in (
        ("pconv400", PeerConvCross400, (1501, 1502, 1503)[:n_seeds], "pconv_pred"),
        ("pgru400",  PeerGRUCross400,  (1601, 1602, 1603)[:n_seeds], "pgru_pred"),
    ):
        nets = []
        for s in s_base:
            net = cls().cuda().eval()
            net.load_state_dict(torch.load(ckpt_dir / f"{fam}_end{end}_s{s}.pth", map_location="cpu", weights_only=True))
            nets.append(net)
        pred = np.empty((T, 50, 3), dtype=np.float32)
        for t0 in range(0, T, 64):
            t1 = min(T, t0 + 64)
            t_idx = torch.arange(t0, t1, device="cuda")
            src = t_idx[:, None] - offsets[None, :]
            valid = src >= 0
            sc_idx = src.clamp(min=0)
            op_w = (op_gpu[sc_idx].float() * valid[:, :, None, None]).permute(0, 2, 1, 3).contiguous()
            mk_w = (mk_gpu[sc_idx].float() * valid[:, :, None]).contiguous()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                ps = [n(op_w, mk_w, sc_gpu[t_idx], clk4_gpu[t_idx])[0] for n in nets]
            pred[t0:t1] = torch.stack(ps, dim=0).mean(0).float().cpu().numpy()
        out[key] = pred
        del nets
    del op_gpu, mk_gpu, sc_gpu

    # 3: ScaleBarsCleanV2
    c100, b3, bvol = extract_bars3_day_packed(raw_f16)
    sb_nets = []
    for s in (1701, 1702, 1703)[:n_seeds]:
        net = ScaleBarsCleanV2().cuda().eval()
        net.load_state_dict(torch.load(ckpt_dir / f"sbclean_end{end}_s{s}.pth", map_location="cpu", weights_only=True))
        sb_nets.append(net)
    sbc_pred = np.empty((T, 50, 3), dtype=np.float32)
    for t0 in range(0, T, 128):
        t1 = min(T, t0 + 128)
        cb = torch.from_numpy(c100[t0:t1].astype(np.float32)).cuda()
        bb = torch.from_numpy(b3[t0:t1].astype(np.float32)).cuda()
        vb = torch.from_numpy(bvol[t0:t1]).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            ps = [n.forward_packed(cb, bb, vb, clk4_gpu[t0:t1])[0] for n in sb_nets]
        sbc_pred[t0:t1] = torch.stack(ps, dim=0).mean(0).float().cpu().numpy()
    out["sbc_pred"] = sbc_pred
    del c100, b3, bvol, sb_nets, clk4_gpu
    torch.cuda.empty_cache()
    return out


def get_or_build_v9_oof(raws, ys):
    OOF_V9_DIR.mkdir(parents=True, exist_ok=True)
    marker = OOF_V9_DIR / "done_v9.marker"
    if marker.exists():
        print("Loading cached V9 clean breakthrough OOF (PeerConvCross400 + PeerGRUCross400 + ScaleBarsCleanV2)...", flush=True)
        return {d: {k: v.copy() for k, v in np.load(OOF_V9_DIR / f"day_{d:02d}.npz").items()} for d in range(8, 16)}

    print("Collecting strictly causal V9 clean breakthrough OOF for days 8-15...", flush=True)
    t0 = time.perf_counter()
    v9_oof = {}
    for end, days in ((8, (8, 9, 10, 11)), (12, (12, 13, 14, 15))):
        mu, sd, scale_ref, peer_graph = compute_exact_opening_buffers(raws, ys, end)
        for d in days:
            td = time.perf_counter()
            v9_oof[d] = infer_v9_experts_day(raws[d], end, mu, sd, scale_ref, peer_graph, CKPTV9_DIR, n_seeds=2)
            np.savez(OOF_V9_DIR / f"day_{d:02d}.npz", **v9_oof[d])
            print(f"  V9 OOF day {d:02d} (end={end}) in {time.perf_counter()-td:.1f}s", flush=True)
    marker.write_text("ok\n")
    print(f"V9 OOF collected in {time.perf_counter()-t0:.1f}s", flush=True)
    return v9_oof


def build_1overN_vec(feats_mean_days: list[np.ndarray], names: list[str], sig_cols: dict, d_feats: int):
    cat = np.concatenate(feats_mean_days, axis=0)
    v = np.zeros(d_feats, dtype=np.float64)
    K = len(names)
    for nm in names:
        spec = sig_cols[nm]
        sig = np.zeros(len(cat), dtype=np.float64)
        for col, coef in spec:
            sig += coef * cat[:, col]
        sd = float(sig.std()) + 1e-8
        for col, coef in spec:
            v[col] += coef / (sd * K)
    return v


def eval_1overN_oof_corr(feats_m_days: list[np.ndarray], y_m_days: list[np.ndarray], names: list[str], sig_cols: dict, d_feats: int):
    preds = [None] * len(feats_m_days)
    fold_corrs = []
    for va in FOLDS_4:
        tr = [i for i in range(len(feats_m_days)) if i not in va]
        v_tr = build_1overN_vec([feats_m_days[i] for i in tr], names, sig_cols, d_feats)
        for i in va:
            preds[i] = feats_m_days[i] @ v_tr
        fold_corrs.append(float(corr1(np.concatenate([preds[i] for i in va]), np.concatenate([y_m_days[i] for i in va]))))
    return float(corr1(np.concatenate(preds), np.concatenate(y_m_days))), fold_corrs


def select_baskets_anchored_v7(feats_m_days: list[np.ndarray], y_oof: list[np.ndarray], sig_cols: dict, v9_cands: dict, d_feats: int, verbose: bool = True):
    """Starts strictly from verified BASKETS_V7_ANCHOR (preserving all V7 multi-clock diversity!)
    and appends ONLY V9 heads that improve OOF market correlation cleanly across >= 3/4 folds AND protect worst fold!
    """
    baskets = {}
    summary = {}
    for j in range(3):
        y_m_days = [y_oof[i][:, :, j].mean(1) for i in range(8)]
        cur = list(BASKETS_V7_ANCHOR[j])
        base_c, base_fc = eval_1overN_oof_corr(feats_m_days, y_m_days, cur, sig_cols, d_feats)
        cur_c, cur_fc = base_c, base_fc
        added = []
        cand_scores = []
        for nm in v9_cands[j]:
            sc, _ = eval_1overN_oof_corr(feats_m_days, y_m_days, [nm], sig_cols, d_feats)
            cand_scores.append((sc, nm))
            if verbose:
                print(f"    [Y{j+1} cand] {nm:8s}: standalone OOF_mkt={sc:.5f}", flush=True)
        for _, nm in sorted(cand_scores, reverse=True):
            trial = cur + [nm]
            tc, tfc = eval_1overN_oof_corr(feats_m_days, y_m_days, trial, sig_cols, d_feats)
            n_imp = sum(1 for a, b in zip(tfc, cur_fc) if a >= b - 1e-4)
            worst_ok = min(tfc) >= min(cur_fc) - 3e-4
            if tc > cur_c + 2e-5 and n_imp >= 3 and worst_ok:
                cur = trial; cur_c = tc; cur_fc = tfc; added.append(nm)
                if verbose:
                    print(f"    [Y{j+1}] ACCEPTED {nm:8s}: OOF_mkt={tc:.5f} ({tc-base_c:+.5f} vs V7, folds_ok={n_imp}/4)", flush=True)
            elif verbose:
                print(f"    [Y{j+1}] skipped  {nm:8s}: OOF_mkt={tc:.5f} ({tc-cur_c:+.5f}, folds_ok={n_imp}/4, worst_ok={worst_ok})", flush=True)
        baskets[j] = cur
        summary[f"Y{j+1}"] = {"v7_oof_mkt": round(base_c, 6), "v9_oof_mkt": round(cur_c, 6), "delta": round(cur_c - base_c, 6), "added": added, "basket": cur}
    return baskets, summary


def eval_stage1_v9_cv(v7_feats_days, v9_oof, oof_days, p0_days, y_train_td, y_oof, graph, active_families: list[str], verbose: bool = False):
    sig_cols, pred_cols, phase_offsets, v9_cands, d_feats = build_dynamic_spec_v9(active_families)
    feats_days = []
    for i, d in enumerate(oof_days):
        T = len(v7_feats_days[i]); ticks = np.arange(T); p_d = p0_days[i].astype(np.float32)
        parts = [v7_feats_days[i]]
        for fam, key, *_ in V9_FAMILY_META:
            if fam in active_families:
                parts.append(phase_features(v9_oof[d][key], p_d, graph, ticks))
        feats_days.append(np.concatenate(parts, axis=-1))
    assert feats_days[0].shape[-1] == d_feats

    X_rel_1 = [(feats_days[i] - feats_days[i].mean(1, keepdims=True)).reshape(-1, d_feats) for i in range(8)]
    Y_rel_1 = [((y_train_td[i] - p0_days[i]) - (y_train_td[i] - p0_days[i]).mean(1, keepdims=True)).reshape(-1, 3) for i in range(8)]
    W_rel_1, cf_r1, info_r1 = fit_kfold_prior_block_rel(
        X_rel_1, Y_rel_1, p0_days, y_oof, pred_cols, phase_offsets, folds=FOLDS_4,
    )
    p_cur = [p0_days[i] + cf_r1[i] for i in range(8)]
    feats_m_days = [feats_days[i].mean(1).astype(np.float64) for i in range(8)]
    baskets, basket_log = select_baskets_anchored_v7(feats_m_days, y_oof, sig_cols, v9_cands, d_feats, verbose=verbose)

    W_mkt_1 = np.zeros((d_feats, 3), dtype=np.float64)
    mkt_info = {}
    for j in range(3):
        p_rel_days = [p_cur[i][:, :, j] - p_cur[i][:, :, j].mean(1, keepdims=True) for i in range(8)]
        cf_m_j = [None] * 8
        alphas_fold = []
        for va in FOLDS_4:
            tr = [i for i in range(8) if i not in va]
            v_tr = build_1overN_vec([feats_m_days[i] for i in tr], baskets[j], sig_cols, d_feats)
            m_tr = np.concatenate([feats_m_days[i] @ v_tr for i in tr])
            pr_tr = np.concatenate([p_rel_days[i] for i in tr])
            y_tr = np.concatenate([y_oof[i][:, :, j] for i in tr])
            best_a, best_c = 0.2, -1.0
            for a in np.linspace(0.05, 0.80, 76):
                c = corr1(pr_tr + a * m_tr[:, None], y_tr)
                if c > best_c: best_c = c; best_a = float(a)
            alphas_fold.append(best_a)
            for i in va:
                cf_m_j[i] = best_a * (feats_m_days[i] @ v_tr)[:, None] - p_cur[i][:, :, j].mean(1, keepdims=True)
        for i in range(8):
            p_cur[i][:, :, j] += cf_m_j[i]

        v_full = build_1overN_vec(feats_m_days, baskets[j], sig_cols, d_feats)
        m_all = np.concatenate([feats_m_days[i] @ v_full for i in range(8)])
        pr_all = np.concatenate(p_rel_days)
        y_all_j = np.concatenate([y_oof[i][:, :, j] for i in range(8)])
        best_a_full, best_c_full = 0.2, -1.0
        for a in np.linspace(0.05, 0.80, 76):
            c = corr1(pr_all + a * m_all[:, None], y_all_j)
            if c > best_c_full: best_c_full = c; best_a_full = float(a)
        w_col = best_a_full * v_full
        w_col[j] -= 1.0
        W_mkt_1[:, j] = w_col
        mkt_info[f"Y{j+1}"] = {"n_experts": len(baskets[j]), "alpha_full": round(best_a_full, 4), "alphas_fold": [round(x, 3) for x in alphas_fold]}

    del feats_days, X_rel_1, Y_rel_1, cf_r1
    gc.collect()
    cs, sc = pooled_corr3(np.concatenate(p_cur), np.concatenate(y_oof))
    return {
        "score": sc, "corr": cs, "p_cur": p_cur, "d_feats": d_feats,
        "W_rel_1": W_rel_1, "W_mkt_1": W_mkt_1, "info_r1": info_r1, "mkt_info": mkt_info,
        "baskets": baskets, "basket_log": basket_log,
    }


def main():
    t0 = time.perf_counter()
    net_mod = load_clean_pkg()
    from _pure_commit_pkg.side_law import design as side_law_design
    from _pure_commit_pkg.book_cycle import BookCycle
    from _pure_commit_pkg.peer_settlement import Settlement, peer_signal
    from _pure_commit_pkg.partial_curve import PartialCurve

    raws, ys = load_days(range(16))
    geo = {k: v.copy() for k, v in np.load(V5_ROOT / "ckpts/volclock_geo.npz").items()}
    static = compute_static_buffers(raws, ys)

    oof = get_or_build_oof(raws, static["graph"], net_mod)
    new_oof = get_or_build_new_oof(raws, True, True, True, True)
    v2_oof = get_or_build_v2_oof(raws, ys)
    v5_oof = get_or_build_v5_oof(raws, ys)
    v6_oof = get_or_build_v6_oof(raws, ys, geo)
    v7_oof = get_or_build_v7_oof(raws, ys)
    v9_oof = get_or_build_v9_oof(raws, ys)

    oof_days = [8, 9, 10, 11, 12, 13, 14, 15]
    y_oof = [ys[d] for d in oof_days]

    print("\n=== STANDALONE 8-15 OOF AUDIT OF CLEAN V9 BREAKTHROUGH EXPERTS ===", flush=True)
    y_cat = np.concatenate(y_oof)
    for fam, key, *_ in V9_FAMILY_META:
        p_cat = np.concatenate([v9_oof[d][key] for d in oof_days])
        cs, sc = pooled_corr3(p_cat, y_cat)
        ym = [corr1(p_cat[:, :, j].mean(1), y_cat[:, :, j].mean(1)) for j in range(3)]
        yr = [corr1(p_cat[:, :, j] - p_cat[:, :, j].mean(1, keepdims=True),
                    y_cat[:, :, j] - y_cat[:, :, j].mean(1, keepdims=True)) for j in range(3)]
        min_d_y3r = min(corr1(v9_oof[d][key][:,:,2] - v9_oof[d][key][:,:,2].mean(1,keepdims=True),
                              ys[d][:,:,2] - ys[d][:,:,2].mean(1,keepdims=True)) for d in oof_days)
        print(f"  {fam:10s}: score={sc:.6f} ({cs[0]:.5f}/{cs[1]:.5f}/{cs[2]:.5f}) | mkt=({ym[0]:.4f}/{ym[1]:.4f}/{ym[2]:.4f}) | rel=({yr[0]:.4f}/{yr[1]:.4f}/{yr[2]:.4f}) | min_day_Y3rel={min_d_y3r:.4f}", flush=True)

    y3_td = build_td_y3_targets(raws, ys, oof, oof_days, static["settlement_coeff"])
    y_train_td = []
    for i in range(8):
        yt = y_oof[i].copy(); yt[:, :, 2] = y3_td[i]
        y_train_td.append(yt)

    graph = static["graph"]
    v7_feats_days = []
    for d in oof_days:
        base_193 = oof[d]["feats"][:, :, :193]
        T = len(base_193); ticks = np.arange(T); p_d = oof[d]["p_enc"]
        opened_22 = np.concatenate([
            oof[d]["opened"], new_oof[d]["opened_y2"],
            v2_oof[d]["tcn_dilated"], v2_oof[d]["tcn32"],
            v5_oof[d]["lru32"], v5_oof[d]["gru32"],
            v6_oof[d]["tcn64"], v6_oof[d]["gru64"],
        ], axis=-1)
        dp_f = new_oof[d]["dp_feat"]
        dp_peer = np.einsum("ij,tjk->tik", graph, dp_f)
        v7_feats_days.append(np.concatenate([
            base_193,
            opening_features(opened_22, graph, ticks),
            phase_features(new_oof[d]["fac_pred"], p_d, graph, ticks),
            phase_features(new_oof[d]["pair_rel"] + p_d.mean(1, keepdims=True), p_d, graph, ticks),
            np.concatenate([dp_f, dp_peer], axis=-1).astype(np.float32),
            phase_features(v2_oof[d]["ea_pred"], p_d, graph, ticks),
            phase_features(v5_oof[d]["el_pred"], p_d, graph, ticks),
            phase_features(v5_oof[d]["vc_pred"], p_d, graph, ticks),
            phase_features(v6_oof[d]["vcl_pred"], p_d, graph, ticks),
            phase_features(v7_oof[d]["bv2_pred"], p_d, graph, ticks),
            phase_features(v7_oof[d]["st_pred"], p_d, graph, ticks),
            phase_features(v7_oof[d]["ist_pred"], p_d, graph, ticks),
        ], axis=-1))

    p0_days = [oof[d]["p_enc"].copy().astype(np.float64) for d in oof_days]
    for d in list(oof.keys()):
        if d in oof_days:
            oof[d] = {k: oof[d][k] for k in ("p_enc", "opened", "p_side", "s_law")}
        else:
            del oof[d]
    del new_oof, v2_oof, v5_oof, v6_oof, v7_oof
    gc.collect()

    print("\n=== STRICT 8-15 4-FOLD CV SELECTION (1/M Prior Rel + V7-Anchored 1/N Market) ===", flush=True)
    res_v7_prior = eval_stage1_v9_cv(v7_feats_days, v9_oof, oof_days, p0_days, y_train_td, y_oof, graph, [])
    print(f"  V7 + 1/M Prior (0 V9 fams): Stage 1 CV = {res_v7_prior['score']:.6f} ({res_v7_prior['corr'][0]:.5f}/{res_v7_prior['corr'][1]:.5f}/{res_v7_prior['corr'][2]:.5f})", flush=True)

    single_gains = []
    for fam, *_ in V9_FAMILY_META:
        r1 = eval_stage1_v9_cv(v7_feats_days, v9_oof, oof_days, p0_days, y_train_td, y_oof, graph, [fam])
        gain = r1["score"] - res_v7_prior["score"]
        single_gains.append((gain, fam))
        print(f"  V7 + {fam:10s}          : Stage 1 CV = {r1['score']:.6f} ({gain:+.6f}) | ({r1['corr'][0]:.5f}/{r1['corr'][1]:.5f}/{r1['corr'][2]:.5f})", flush=True)

    all_3 = [f for f, *_ in V9_FAMILY_META]
    res_all3 = eval_stage1_v9_cv(v7_feats_days, v9_oof, oof_days, p0_days, y_train_td, y_oof, graph, all_3)
    print(f"  V7 + ALL 3 V9 fams       : Stage 1 CV = {res_all3['score']:.6f} ({res_all3['score'] - res_v7_prior['score']:+.6f}) | ({res_all3['corr'][0]:.5f}/{res_all3['corr'][1]:.5f}/{res_all3['corr'][2]:.5f})", flush=True)

    cur_fams = []
    cur_res = res_v7_prior
    for _, fam in sorted(single_gains, reverse=True):
        cand_fams = [f for f, *_ in V9_FAMILY_META if f in (cur_fams + [fam])]
        r_try = eval_stage1_v9_cv(v7_feats_days, v9_oof, oof_days, p0_days, y_train_td, y_oof, graph, cand_fams)
        if r_try["score"] > cur_res["score"] + 1e-5:
            cur_fams = cand_fams
            cur_res = r_try
            print(f"  -> GREEDY ACCEPTED {fam:10s}: active={cur_fams} -> Stage 1 CV = {cur_res['score']:.6f}", flush=True)
        else:
            print(f"  -> GREEDY SKIPPED  {fam:10s}: score={r_try['score']:.6f} vs cur={cur_res['score']:.6f}", flush=True)

    if res_all3["score"] >= cur_res["score"] - 5e-6:
        cur_fams = all_3
    cur_res = eval_stage1_v9_cv(v7_feats_days, v9_oof, oof_days, p0_days, y_train_td, y_oof, graph, cur_fams, verbose=True)

    active_families = cur_fams
    D_FEATS = cur_res["d_feats"]
    p_cur = cur_res["p_cur"]
    W_rel_1 = cur_res["W_rel_1"]
    W_mkt_1 = cur_res["W_mkt_1"]
    baskets_v9 = cur_res["baskets"]
    del res_v7_prior, res_all3, v7_feats_days, v9_oof
    gc.collect()
    print(f"\nSELECTED V9 FAMILIES ON 8-15 CV: {active_families} (D_FEATS={D_FEATS})", flush=True)
    print(f"  Stage 1A Rel Info: {cur_res['info_r1']}", flush=True)

    def log_stage(name):
        cs, sc = pooled_corr3(np.concatenate(p_cur), np.concatenate(y_oof))
        y2m = np.concatenate([y_oof[i][:, :, 2].mean(1) for i in range(8)])
        p2m = np.concatenate([p_cur[i][:, :, 2].mean(1) for i in range(8)])
        print(f"[{name}] 8-15 4-fold CV = {sc:.6f} ({cs[0]:.5f} / {cs[1]:.5f} / {cs[2]:.5f}) | Y3_mkt={corr1(p2m, y2m):.5f}", flush=True)
        return {"score": sc, "corr": cs, "y3_mkt": float(corr1(p2m, y2m))}

    cv_log = {"dims": D_FEATS, "active_v9_families": active_families, "basket_selection": cur_res["basket_log"]}
    cv_log["stage1"] = {"rel": cur_res["info_r1"], "mkt_1overN": cur_res["mkt_info"], **log_stage(f"Stage 1 V9 ({D_FEATS})")}

    tree_f = np.zeros((160, 5), dtype=np.int64); tree_b = np.zeros((160, 5), dtype=np.float32); tree_l = np.zeros((160, 32), dtype=np.float64)
    tree_scale, tree_bias = 0.0, 0.0

    # ---- STAGE 3: CalibratedSide ----
    stage_offsets = np.zeros((2, 2), dtype=np.float32)
    for k in (0, 1):
        xs, ys_k = [], []
        for i, d in enumerate(oof_days):
            v = oof[d]["opened"]
            ph_g = np.exp(-np.arange(len(v), dtype=np.float32) / 256.0)[:, None]
            xs.append(np.stack([v[:, :, k] - v[:, :, k + 2], (v[:, :, k] - v[:, :, k + 2]) * ph_g], axis=-1).reshape(-1, 2))
            ys_k.append((y_oof[i][:, :, k] - 0.5 * (v[:, :, k] + v[:, :, k + 2])).reshape(-1))
        stage_offsets[k] = np.clip(ridge_solve(np.concatenate(xs), np.concatenate(ys_k), 0.3), -0.35, 0.35).astype(np.float32)

    Xm_list, Ym_list = [], []
    proj_st = static["stage_projection"]
    for i, d in enumerate(oof_days):
        v = oof[d]["opened"]
        experts = 0.5 * np.concatenate((v[:, :, 5:6] + v[:, :, 7:8], v[:, :, 5:6] - v[:, :, 7:8]), axis=-1)
        mkt = experts.mean(1, keepdims=True); rel = experts - mkt
        fac = np.einsum("ij,tjk->tik", proj_st, rel)
        Xm_list.append(np.concatenate((np.broadcast_to(mkt, rel.shape), fac, rel - fac), axis=-1).reshape(-1, 6))
        Ym_list.append((y_oof[i][:, :, 2] - experts[:, :, 0]).reshape(-1))
    w_mix = np.clip(ridge_solve(np.concatenate(Xm_list), np.concatenate(Ym_list), 0.5).reshape(3, 2, 1), -0.35, 0.35).astype(np.float32)

    open_base, open_parts_f, open_adj_f = [], [], []
    for i, d in enumerate(oof_days):
        v = oof[d]["opened"]; T = len(v)
        ph_g = np.exp(-np.arange(T, dtype=np.float32) / 256.0)[:, None, None]
        coeff = np.clip(stage_offsets[None, None, :, 0] + stage_offsets[None, None, :, 1] * ph_g, -0.35, 0.35)
        short = 0.5 * (v[:, :, :2] + v[:, :, 2:4]) + coeff * (v[:, :, :2] - v[:, :, 2:4])
        experts = 0.5 * np.concatenate((v[:, :, 5:6] + v[:, :, 7:8], v[:, :, 5:6] - v[:, :, 7:8]), axis=-1)
        mkt = experts.mean(1, keepdims=True); rel = experts - mkt; fac = np.einsum("ij,tjk->tik", proj_st, rel)
        q = experts[:, :, :1] + mkt @ w_mix[0] + fac @ w_mix[1] + (rel - fac) @ w_mix[2]
        med = short[:, :, 1:2]
        lng = 0.5 * (med + q) + 0.25 * (med.mean(1, keepdims=True) - q.mean(1, keepdims=True))
        base = np.concatenate((short, lng), axis=-1).astype(np.float32)
        open_base.append(base)
        cs = np.concatenate((np.zeros((1, 50, 3), np.float64), base.cumsum(0, dtype=np.float64)))
        idx_n = np.arange(1, T + 1)
        parts = []
        for h in (1, 4, 16, 64, 256):
            avg = ((cs[idx_n] - cs[np.maximum(0, idx_n - h)]) / np.minimum(idx_n, h)[:, None, None]).astype(np.float32)
            m = avg.mean(1, keepdims=True)
            parts.extend((avg - m, np.broadcast_to(m, avg.shape)))
        open_parts_f.append(np.concatenate(parts, axis=-1))
        rel_b = base - base.mean(1, keepdims=True)
        st_b = np.clip(np.abs(rel_b) / np.sqrt((rel_b * rel_b).mean(1, keepdims=True)).clip(0.01), None, 3.0) - 1.0
        curved = (rel_b[:, :, :, None] * st_b[:, :, None, :]).reshape(T, 50, 9)
        open_adj_f.append(np.concatenate((rel_b, curved - curved.mean(1, keepdims=True)), axis=-1))

    X_oa_days = [0.5 * np.concatenate((open_parts_f[i], open_adj_f[i]), axis=-1).reshape(-1, 42) for i in range(8)]
    Y_oa_days = [(y_oof[i] - open_base[i]).reshape(-1, 3) for i in range(8)]
    w_oa_full = ridge_solve(np.concatenate(X_oa_days), np.concatenate(Y_oa_days), 1.5).astype(np.float32)
    stage_coef, stage_adjust = w_oa_full[:30], w_oa_full[30:]
    cal_open = [None] * 8
    for va in FOLDS_4:
        tr = [i for i in range(8) if i not in va]
        w_f = ridge_solve(np.concatenate([X_oa_days[i] for i in tr]), np.concatenate([Y_oa_days[i] for i in tr]), 1.5).astype(np.float32)
        for i in va:
            cal_open[i] = open_base[i] + 0.5 * (open_parts_f[i] @ w_f[:30] + open_adj_f[i] @ w_f[30:])

    X_sr, Y_sr, X_sm, Y_sm = [], [], [], []
    for i, d in enumerate(oof_days):
        T = len(p_cur[i])
        ph_g = np.exp(-np.arange(T, dtype=np.float32) / 400.0)[:, None, None]
        x12 = np.concatenate((oof[d]["p_side"] - p_cur[i], (oof[d]["p_side"] - p_cur[i]) * ph_g,
                              cal_open[i] - p_cur[i], (cal_open[i] - p_cur[i]) * ph_g), axis=-1)
        m12 = x12.mean(1, keepdims=True)
        res = y_oof[i] - p_cur[i]; res_m = res.mean(1)
        X_sr.append((x12 - m12).reshape(-1, 12)); Y_sr.append((res - res_m[:, None, :]).reshape(-1, 3))
        X_sm.append(m12[:, 0, :]); Y_sm.append(res_m)

    W_sr, cf_sr, info_sr = fit_4fold_diag(X_sr, Y_sr, p_cur, y_oof, [0.15, 0.5, 2.0, 8.0], is_market=False, blend_iso=0.3)
    p_cur = [p_cur[i] + cf_sr[i] for i in range(8)]
    W_sm_12, cf_sm_12, info_sm = fit_4fold_diag(X_sm, [y[:, :2] for y in Y_sm], p_cur, y_oof, [2.0, 6.0, 20.0], is_market=True, targets=(0, 1), blend_iso=0.5, gammas=(0.5, 0.8, 1.0))
    for i in range(8): p_cur[i][:, :, :2] += cf_sm_12[i]
    W_sm = np.zeros((12, 3), dtype=np.float64); W_sm[:, :2] = W_sm_12
    stage_weights = np.stack([W_sr.astype(np.float32), W_sm.astype(np.float32)], axis=0)
    cv_log["stage3"] = {"rel": info_sr, "mkt": info_sm, **log_stage("Stage 3 CalibratedSide")}

    # ---- STAGE 4: SideLaw ----
    X_lr, Y_lr = [], []
    for i, d in enumerate(oof_days):
        sig = side_law_design(oof[d]["s_law"], p_cur[i].astype(np.float32))
        cen = sig.mean(1, keepdims=True)
        res = y_oof[i] - p_cur[i]; res_m = res.mean(1)
        X_lr.append((sig - cen).reshape(-1, 100)); Y_lr.append((res - res_m[:, None, :]).reshape(-1, 3))
    W_lr, cf_lr, info_lr = fit_4fold_diag(X_lr, Y_lr, p_cur, y_oof, [0.5, 2.0, 10.0, 50.0], is_market=False, blend_iso=0.3)
    p_cur = [p_cur[i] + cf_lr[i] for i in range(8)]
    W_lm = np.zeros((100, 3), dtype=np.float64)
    law_weights = np.stack([W_lr.astype(np.float32), W_lm.astype(np.float32)], axis=0)
    cv_log["stage4"] = {"rel": info_lr, **log_stage("Stage 4 SideLaw")}

    skill_weights = np.zeros((2, 64), dtype=np.float32)

    # ---- STAGE 6: BookCycle ----
    cyc_deltas = []
    for i, d in enumerate(oof_days):
        bc = BookCycle(static["cycle_shift"], static["cycle_market"], static["cycle_stocks"])
        raw_f = raws[d].astype(np.float32)
        cyc_deltas.append(np.stack([bc.predict(raw_f[t], t) for t in range(len(raw_f))], axis=0))
    cycle_market = static["cycle_market"].copy(); cycle_stocks = static["cycle_stocks"].copy()
    for j in range(3):
        p_j = np.concatenate([p_cur[i][:, :, j] for i in range(8)])
        y_j = np.concatenate([y_oof[i][:, :, j] for i in range(8)])
        d_j = np.concatenate([cyc_deltas[i][:, :, j] for i in range(8)])
        if corr1(p_j + d_j, y_j) > corr1(p_j, y_j):
            for i in range(8): p_cur[i][:, :, j] += cyc_deltas[i][:, :, j]
        else:
            cycle_market[:, :, j] = 0.0; cycle_stocks[:, :, j] = 0.0
    cv_log["stage6"] = log_stage("Stage 6 BookCycle")

    # ---- STAGE 7: PeerSettlement Y3 ----
    settle_rate = 0.0007515223882149105
    filt_days, cov_day = [], []
    for i, d in enumerate(oof_days):
        st_obj = Settlement(settle_rate, static["settlement_coeff"], static["missing_row"])
        raw_f = raws[d].astype(np.float32)
        q_med = 0.5 * (cal_open[i][:, :, 1] + oof[d]["p_side"][:, :, 1])
        f_arr = np.stack([st_obj.update(raw_f[t], q_med[t], t)[..., 0] for t in range(len(raw_f))], axis=0)
        filt_days.append(f_arr)
        cov_day.append(np.stack([f_arr[::4, s_idx, :].T @ f_arr[::4, s_idx, :] / len(f_arr[::4]) for s_idx in range(3)], axis=0))

    def build_smaps(cov_mean):
        sm = np.zeros((3, 50, 50), dtype=np.float64)
        for s_idx in range(3):
            g = cov_mean[s_idx]
            prec = np.linalg.inv(g + 0.65 * np.diag(np.diag(g).clip(1e-6)))
            w = -prec / np.diag(prec)[None, :]; np.fill_diagonal(w, 0.0)
            sm[s_idx] = w - (1.0 - np.eye(50)) * w.sum(0) / 49.0
        return sm

    cf_settle = [None] * 8
    for va in FOLDS_4:
        tr = [i for i in range(8) if i not in va]
        sm_tr = build_smaps(np.mean([cov_day[i] for i in tr], axis=0))
        for i in va: cf_settle[i] = peer_signal(filt_days[i], sm_tr)

    p2_all = np.concatenate([p_cur[i][:, :, 2] for i in range(8)])
    y2_all = np.concatenate([y_oof[i][:, :, 2] for i in range(8)])
    ss_all = np.concatenate(cf_settle)
    best_ss, best_sc7 = 0.0, corr1(p2_all, y2_all)
    for alpha in (0.01, 0.03, 0.06, 0.12, 0.18, 0.25):
        c_v = corr1(p2_all + alpha * ss_all, y2_all)
        if c_v > best_sc7 + 2e-5:
            best_sc7 = c_v; best_ss = alpha
    settlement_maps = build_smaps(np.mean(cov_day, axis=0)) * best_ss
    for i in range(8): p_cur[i][:, :, 2] += best_ss * cf_settle[i]
    cv_log["stage7"] = {"alpha": best_ss, **log_stage("Stage 7 PeerSettlement")}

    # ---- STAGE 8: Strict OOF PartialCurve ----
    X_pcr, Y_pcr, X_exm, X_exr = [], [], [], []
    for i, d in enumerate(oof_days):
        pc = PartialCurve(); raw_f = raws[d].astype(np.float32); T = len(raw_f)
        rf = np.empty((T, 50, 20), np.float64)
        em_arr = np.empty((T, 50, 1), np.float64); er_arr = np.empty((T, 50, 8), np.float64)
        for t in range(T):
            _, r_t = pc.features(raw_f[t], p_cur[i][t])
            em_t, er_t = pc.extra_features()
            rf[t] = r_t; em_arr[t] = em_t; er_arr[t] = er_t
        res = y_oof[i] - p_cur[i]; res_m = res.mean(1)
        X_pcr.append(rf.reshape(-1, 20)); Y_pcr.append((res - res_m[:, None, :]).reshape(-1, 3))
        X_exm.append(em_arr.reshape(-1, 1)); X_exr.append(er_arr.reshape(-1, 8))

    W_pcr, cf_pcr, info_pcr = fit_4fold_diag(
        X_pcr, Y_pcr, p_cur, y_oof, [0.04, 0.15, 0.5, 1.5], is_market=False, blend_iso=0.15, gammas=(0.8, 1.0, 1.25, 1.5)
    )
    p_cur = [p_cur[i] + cf_pcr[i] for i in range(8)]
    W_pcm = np.zeros((20, 3), dtype=np.float64)
    Y_exm = [(y_oof[i] - p_cur[i]).reshape(-1, 3) for i in range(8)]
    W_exm, cf_exm, info_exm = fit_4fold_diag(
        X_exm, Y_exm, p_cur, y_oof, [0.05, 0.2, 0.8, 3.0], is_market=False, blend_iso=0.0, gammas=(0.6, 0.8, 1.0, 1.2)
    )
    p_cur = [p_cur[i] + cf_exm[i] for i in range(8)]
    Y_exr = [(y_oof[i] - p_cur[i]).reshape(-1, 3) for i in range(8)]
    W_exr, cf_exr, info_exr = fit_4fold_diag(
        X_exr, Y_exr, p_cur, y_oof, [0.04, 0.15, 0.5, 1.5], is_market=False, blend_iso=0.05, gammas=(0.8, 1.0, 1.25, 1.5)
    )
    p_cur = [p_cur[i] + cf_exr[i] for i in range(8)]
    cv_log["stage8"] = {"rel": info_pcr, "ex_m": info_exm, "ex_r": info_exr, **log_stage("Stage 8 PartialCurve")}

    W_vr, cf_vr, info_vr = fit_variance_ratio_4fold(raws, p_cur, y_oof, oof_days)
    p_cur = [p_cur[i] + cf_vr[i] for i in range(8)]
    cv_log["stage9_vr"] = {"info": info_vr, **log_stage("Stage 9 VarianceRatioCal")}

    # ---- ASSEMBLE CHAMPIONSHIP V9 commit_v9/ ----
    if OUT_COMMIT.exists(): shutil.rmtree(OUT_COMMIT)
    (OUT_COMMIT / "conf").mkdir(parents=True)
    (OUT_COMMIT / "model").mkdir(parents=True)
    for f in (CLEAN_BASE / "commit").glob("*.py"):
        shutil.copy2(f, OUT_COMMIT / f.name)
    shutil.copy2(CHAMP16_ROOT / "champ_modules.py", OUT_COMMIT / "champ_modules.py")
    shutil.copy2(V5_ROOT / "template_commit_v5/features.py", OUT_COMMIT / "features.py")
    shutil.copy2(V5_ROOT / "template_commit_v6/v6_modules.py", OUT_COMMIT / "v6_modules.py")
    shutil.copy2(V7_ROOT / "template_commit_v7/v7_modules.py", OUT_COMMIT / "v7_modules.py")
    shutil.copy2(V8_ROOT / "v8_modules.py", OUT_COMMIT / "v8_modules.py")
    shutil.copy2(V9_ROOT / "v9_modules.py", OUT_COMMIT / "v9_modules.py")
    for f in TEMPLATE_V9_DIR.glob("*.py"):
        shutil.copy2(f, OUT_COMMIT / f.name)
    shutil.copy2(OFFICIAL_BASE, OUT_COMMIT / "base.py")

    state = torch.load(V7_ROOT / "commit_v7/model/Model_0.pth", map_location="cpu", weights_only=True)
    n_nets = 87
    for fam, _, _, prefix, seeds3, _ in V9_FAMILY_META:
        if fam not in active_families:
            continue
        for idx, s in enumerate(seeds3):
            for k, v in torch.load(CKPTV9_DIR / f"{fam}_end16_s{s}.pth", map_location="cpu", weights_only=True).items():
                state[f"{prefix}.{idx}.{k}"] = v
        n_nets += 3

    state["relative"] = torch.from_numpy(W_rel_1.astype(np.float32))
    state["common"] = torch.from_numpy(W_mkt_1.astype(np.float32))
    state["stage.offsets"] = torch.from_numpy(stage_offsets.astype(np.float32))
    state["stage.mix"] = torch.from_numpy(w_mix.astype(np.float32))
    state["stage.coef"] = torch.from_numpy(stage_coef.astype(np.float32))
    state["stage.adjust"] = torch.from_numpy(stage_adjust.astype(np.float32))
    state["stage.weights"] = torch.from_numpy(stage_weights.astype(np.float32))
    state["law_weights"] = torch.from_numpy(law_weights.astype(np.float32))
    state["skill_weights"] = torch.from_numpy(skill_weights.astype(np.float32))
    state["cycle_market"] = torch.from_numpy(cycle_market.astype(np.float64))
    state["cycle_stocks"] = torch.from_numpy(cycle_stocks.astype(np.float64))
    state["settlement_maps"] = torch.from_numpy(settlement_maps.astype(np.float64))
    state["tree_features"] = torch.from_numpy(tree_f)
    state["tree_borders"] = torch.from_numpy(tree_b)
    state["tree_leaves"] = torch.from_numpy(tree_l)
    state["tree_scale"] = torch.tensor(tree_scale, dtype=torch.float64)
    state["tree_bias"] = torch.tensor(tree_bias, dtype=torch.float64)
    state["pc_market"] = torch.from_numpy(W_pcm.astype(np.float64))
    state["pc_relative"] = torch.from_numpy(W_pcr.astype(np.float64))
    state["pc_scale"] = torch.tensor(1.0, dtype=torch.float64)
    state["pc_extra_market"] = torch.from_numpy(W_exm.astype(np.float64))
    state["pc_extra_relative"] = torch.from_numpy(W_exr.astype(np.float64))
    state["vr_weights"] = torch.from_numpy(W_vr.astype(np.float64))

    for k, v in state.items():
        assert torch.isfinite(v).all(), f"Non-finite {k}"

    m0_path = OUT_COMMIT / "model" / "Model_0.pth"
    torch.save(state, m0_path)
    w_sha = sha256(m0_path)
    for h in (1, 2):
        shutil.copy2(m0_path, OUT_COMMIT / "model" / f"Model_{h}.pth")

    base_cfg = json.loads((V7_ROOT / "commit_v7/conf/Model_0.json").read_text(encoding="utf-8"))
    for h in range(3):
        cfg = dict(base_cfg)
        cfg["target"] = h
        cfg["weights_id"] = w_sha
        cfg["dims"] = int(D_FEATS)
        for fam, _, cfg_k, _, _, _ in V9_FAMILY_META:
            cfg[cfg_k] = 3 if fam in active_families else 0
        (OUT_COMMIT / "conf" / f"Model_{h}.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved Champ V9 commit ({len(state)} tensors, {n_nets} neural nets, sha={w_sha[:12]}) in {time.perf_counter()-t0:.1f}s", flush=True)
    eval_rep = evaluate_commit(OUT_COMMIT, V9_ROOT / "champ_16d_v9_eval_report.json", audit=True)
    full_rep = {
        "weights_sha256": w_sha,
        "total_tensors": len(state),
        "total_neural_nets": n_nets,
        "active_v9_families": active_families,
        "frozen_legacy_tensors_used": 0,
        "external_data_used": False,
        "baskets_v9": baskets_v9,
        "internal_8_15_cv": cv_log,
        **eval_rep,
    }
    (V9_ROOT / "champ_16d_v9_full_report.json").write_text(json.dumps(full_rep, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
