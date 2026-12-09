"""Championship V9 Clean Breakthrough Trainer (100% pure public.parquet, 0 extra CPU cost, 100% V7 anti-overfit loss!):
Trains our 3 highest-signal new architectures with EXACT 1/vol-normalized `joint_v7_loss` + 4-dim smooth `intraday_clock`:
1. PeerConvCross400 (`pconv400`): Full 400-d Own+Market+Peer 64-tick Multi-Scale Conv-Bar + 2-Layer 50-Stock SwiGLU Transformer.
2. PeerGRUCross400  (`pgru400`) : Full 400-d Own+Market+Peer 64-tick Dual-GRU + Shared Market GRU + 2-Layer 50-Stock SwiGLU Transformer.
3. ScaleBarsCleanV2 (`sbclean`) : Full-Tick 3-Scale (1, 4, 12) Candlestick Cross-Scale Conv + 2-Layer 50-Stock SwiGLU Transformer.
"""
from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

STUDY = Path(r"C:\Users\asus\Desktop\图灵杯\remote_review\v5_deployment_20261204")
CLEAN_COMMIT = STUDY / "clean_submit_20261207" / "commit"
PURE_ROOT = STUDY / "pure_16d_20261207"
CHAMP16_ROOT = STUDY / "champ_16d_20261207"
V5_ROOT = STUDY / "champ_v5_20261208"
V7_ROOT = STUDY / "champ_v7_20261208"
V8_ROOT = STUDY / "champ_v8_20261209"
V9_ROOT = STUDY / "champ_v9_20261209"

sys.path.insert(0, str(V9_ROOT))
sys.path.insert(0, str(V8_ROOT))
sys.path.insert(0, str(V7_ROOT))
sys.path.insert(0, str(V5_ROOT))
sys.path.insert(0, str(CHAMP16_ROOT))
sys.path.insert(0, str(PURE_ROOT))
sys.path.insert(0, str(CLEAN_COMMIT))

from train_rolling_oof import load_all_days, exposure_and_beta
from train_peer_tcn_wide import compute_exact_opening_buffers, day_peer_bank
from train_v7_breakthroughs import intraday_clock, multi_horizon_aux_day, joint_v7_loss
from train_v8_breakthroughs import extract_bars3_day_packed
from v9_modules import PeerConvCross400, PeerGRUCross400, ScaleBarsCleanV2


class Panel400BankV9:
    def __init__(self, raws, ys, end: int):
        mu, sd, scale_ref, peer_graph = compute_exact_opening_buffers(raws, ys, end)
        self.op_days, self.mk_days, self.sc_days, self.y_days, self.aux_days, self.clk_days = [], [], [], [], [], []
        for d in range(end):
            own, peer, moments, sc = day_peer_bank(raws[d], mu, sd, scale_ref, peer_graph)
            op = np.concatenate([own, peer], axis=-1)
            self.op_days.append(torch.from_numpy(op).cuda())
            self.mk_days.append(torch.from_numpy(moments).cuda())
            self.sc_days.append(torch.from_numpy(sc).cuda())
            self.y_days.append(torch.from_numpy(ys[d]).cuda())
            self.aux_days.append(torch.from_numpy(multi_horizon_aux_day(raws[d])).cuda())
            self.clk_days.append(torch.from_numpy(intraday_clock(np.arange(len(raws[d])))).cuda())
        self.offsets = torch.arange(63, -1, -1, device="cuda")

    def gather(self, d: int, t_idx: torch.Tensor):
        src = t_idx[:, None] - self.offsets[None, :]
        valid = src >= 0
        sc_idx = src.clamp(min=0)
        op_win = (self.op_days[d][sc_idx].float() * valid[:, :, None, None]).permute(0, 2, 1, 3).contiguous()
        mk_win = (self.mk_days[d][sc_idx].float() * valid[:, :, None]).contiguous()
        return op_win, mk_win, self.sc_days[d][t_idx], self.clk_days[d][t_idx], self.y_days[d][t_idx], self.aux_days[d][t_idx].float()


def train_panel400_families(raws, ys, end: int, tasks: list[str], out_dir: Path):
    fams = []
    if "pconv400" in tasks:
        s_list = [1501, 1502, 1503] if end >= 16 else [1501, 1502]
        need = [s for s in s_list if not (out_dir / f"pconv400_end{end}_s{s}.pth").exists()]
        if need:
            fams.append(("pconv400", PeerConvCross400, need))
    if "pgru400" in tasks:
        s_list = [1601, 1602, 1603] if end >= 16 else [1601, 1602]
        need = [s for s in s_list if not (out_dir / f"pgru400_end{end}_s{s}.pth").exists()]
        if need:
            fams.append(("pgru400", PeerGRUCross400, need))
    if not fams:
        print(f"Skip existing panel400 families for end={end}", flush=True)
        return

    t_prep = time.perf_counter()
    bank = Panel400BankV9(raws, ys, end)
    port, beta = exposure_and_beta(raws, end)
    print(f"Prepared Panel400BankV9 end={end} in {time.perf_counter()-t_prep:.1f}s", flush=True)

    batch_sz = 36
    for family, cls, needed in fams:
        for seed in needed:
            t0 = time.perf_counter()
            rng = np.random.default_rng(seed)
            torch.manual_seed(seed)
            net = cls().cuda()
            net.port.copy_(torch.from_numpy(port)); net.beta.copy_(torch.from_numpy(beta))
            ema = cls().cuda(); ema.load_state_dict(net.state_dict())
            opt = torch.optim.AdamW(net.parameters(), lr=7.5e-4, weight_decay=0.025)

            for ep in range(1, 17):
                all_pairs = []
                for d in range(end):
                    for tk in range((ep + d) % 4, len(raws[d]) - 1, 4):
                        all_pairs.append((d, tk))
                rng.shuffle(all_pairs)
                for b0 in range(0, len(all_pairs) - batch_sz + 1, batch_sz):
                    by_d = {}
                    for d, tk in all_pairs[b0:b0 + batch_sz]:
                        by_d.setdefault(d, []).append(tk)
                    ops, mks, vs, clks, ys_b, auxs = [], [], [], [], [], []
                    for d, tlist in by_d.items():
                        ix = torch.as_tensor(tlist, device="cuda", dtype=torch.long)
                        op_d, mk_d, v_d, c_d, y_d, a_d = bank.gather(d, ix)
                        ops.append(op_d); mks.append(mk_d); vs.append(v_d); clks.append(c_d); ys_b.append(y_d); auxs.append(a_d)
                    op_w = torch.cat(ops, dim=0); mk_w = torch.cat(mks, dim=0)
                    vol = torch.cat(vs, dim=0); clk = torch.cat(clks, dim=0)
                    yy = torch.cat(ys_b, dim=0); aux_t = torch.cat(auxs, dim=0)
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, aux_p, loc, mkt = net(op_w, mk_w, vol, clk)
                    loss = joint_v7_loss(loc, mkt, aux_p, yy, aux_t, vol, net.beta)
                    opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                    with torch.no_grad():
                        torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.015)
                if ep in (6, 11, 14):
                    for g1 in opt.param_groups:
                        g1["lr"] *= 0.55
            out_p = out_dir / f"{family}_end{end}_s{seed}.pth"
            torch.save({k: v.detach().cpu() for k, v in ema.state_dict().items()}, out_p)
            print(f"Saved {out_p.name} in {time.perf_counter()-t0:.1f}s", flush=True)
            del net, ema, opt
            torch.cuda.empty_cache()

    del bank
    gc.collect(); torch.cuda.empty_cache()


def train_scale_bars_clean(raws, ys, end: int, seeds: list[int], out_dir: Path):
    needed = [s for s in seeds if not (out_dir / f"sbclean_end{end}_s{s}.pth").exists()]
    if not needed:
        print(f"Skip existing sbclean end={end} seeds={seeds}", flush=True)
        return
    t_prep = time.perf_counter()
    cur_cpu, b3_cpu, vol_cpu, aux_cpu, clk_cpu = [], [], [], [], []
    for d in range(end):
        c100, b3, bvol = extract_bars3_day_packed(raws[d])
        cur_cpu.append(c100); b3_cpu.append(b3); vol_cpu.append(bvol)
        aux_cpu.append(multi_horizon_aux_day(raws[d]))
        clk_cpu.append(intraday_clock(np.arange(len(raws[d]))))
    port, beta = exposure_and_beta(raws, end)
    print(f"Prepared ScaleBarsCleanV2 end={end} ({sum(len(x) for x in cur_cpu):,} ticks) in {time.perf_counter()-t_prep:.1f}s", flush=True)

    for seed in needed:
        t0 = time.perf_counter()
        torch.manual_seed(seed)
        net = ScaleBarsCleanV2().cuda()
        net.port.copy_(torch.from_numpy(port)); net.beta.copy_(torch.from_numpy(beta))
        ema = ScaleBarsCleanV2().cuda(); ema.load_state_dict(net.state_dict())
        opt = torch.optim.AdamW(net.parameters(), lr=7.5e-4, weight_decay=0.025)

        for ep in range(1, 17):
            c_e, b_e, v_e, y_e, a_e, ck_e = [], [], [], [], [], []
            for d in range(end):
                sl = slice((ep + d) % 4, len(raws[d]) - 1, 4)
                c_e.append(cur_cpu[d][sl]); b_e.append(b3_cpu[d][sl])
                v_e.append(vol_cpu[d][sl]); y_e.append(ys[d][sl])
                a_e.append(aux_cpu[d][sl]); ck_e.append(clk_cpu[d][sl])
            cb = torch.from_numpy(np.concatenate(c_e, axis=0)).cuda()
            bb = torch.from_numpy(np.concatenate(b_e, axis=0)).cuda()
            vb = torch.from_numpy(np.concatenate(v_e, axis=0)).cuda()
            yb = torch.from_numpy(np.concatenate(y_e, axis=0)).cuda()
            ab = torch.from_numpy(np.concatenate(a_e, axis=0)).cuda()
            ckb = torch.from_numpy(np.concatenate(ck_e, axis=0)).cuda()
            n = len(cb)
            for ids in torch.randperm(n, device="cuda").split(48):
                if len(ids) < 16:
                    continue
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    _, aux_p, loc, mkt = net.forward_packed(cb[ids].float(), bb[ids].float(), vb[ids], ckb[ids])
                loss = joint_v7_loss(loc, mkt, aux_p, yb[ids], ab[ids].float(), vb[ids], net.beta)
                opt.zero_grad(set_to_none=True); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
                with torch.no_grad():
                    torch._foreach_lerp_(list(ema.parameters()), list(net.parameters()), 0.015)
            del cb, bb, vb, yb, ab, ckb
            if ep in (6, 11, 14):
                for g1 in opt.param_groups:
                    g1["lr"] *= 0.55
        out_p = out_dir / f"sbclean_end{end}_s{seed}.pth"
        torch.save({k: v.detach().cpu() for k, v in ema.state_dict().items()}, out_p)
        print(f"Saved {out_p.name} in {time.perf_counter()-t0:.1f}s", flush=True)
        del net, ema, opt
        torch.cuda.empty_cache()

    del cur_cpu, b3_cpu, vol_cpu, aux_cpu, clk_cpu
    gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ends", type=int, nargs="+", default=[8, 12, 16])
    ap.add_argument("--n-days", type=int, default=16)
    ap.add_argument("--tasks", type=str, nargs="+", default=["pconv400", "pgru400", "sbclean"])
    ap.add_argument("--out-dir", type=str, default=str(V9_ROOT / "ckpts"))
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    raws, ys = load_all_days(args.n_days)

    for end in args.ends:
        print(f"\n========== TRAINING V9 CLEAN BREAKTHROUGH EXPERTS: end={end} ==========", flush=True)
        train_panel400_families(raws, ys, end, args.tasks, out_dir)
        if "sbclean" in args.tasks:
            seeds = [1701, 1702, 1703] if end >= 16 else [1701, 1702]
            train_scale_bars_clean(raws, ys, end, seeds, out_dir)

    print("ALL V9 CLEAN BREAKTHROUGH EXPERTS TRAINED SUCCESSFULLY!", flush=True)


if __name__ == "__main__":
    main()
