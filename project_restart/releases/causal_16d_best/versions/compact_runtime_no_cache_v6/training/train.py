"""End-to-end cache-free training of multi-expert multi-seed CompactEventModel (v6) from raw parquet."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from commit.network import CompactEventModel
from commit.partial_curve import EXTRA_FEATURE_NAMES

from .raw_memory import RawMemoryDataset
from .geometry import (
    basket_graph,
    factor_projectors,
    quote_lattice_geometry,
    opening_norm_stats,
    opening_peer_graph,
    spectral_projector,
    compounded_settlement_geometry,
)
from .experts import (
    train_event_nets,
    infer_event_nets,
    train_event_attn_nets,
    infer_event_attn_nets,
    train_intraday_seq_nets,
    infer_intraday_seq_nets,
    train_book_nets,
    infer_book_nets,
    train_pressure_nets,
    infer_pressure_nets,
    train_scale_nets,
    infer_scale_nets,
    train_side_nets,
    infer_side_nets,
    train_opening_panel,
    infer_opening_panel,
)
from .readouts import (
    CV_BLOCKS,
    build_base_fields,
    build_oof_consensus_teacher,
    fit_linear_readout,
    fit_y3_trees,
    fit_calibrated_side,
    fit_side_law,
    fit_matured_skill,
    fit_book_cycle,
    fit_peer_settlement,
    fit_partial_curve_readout,
    pooled_corr,
    weighted_score,
)


CV_SEED_SPEC = {
    "event": (539, 1539),
    "book": (281, 1281),
    "pressure": (9883,),
    "scale": (7221,),
    "side": (3364,),
    "event_attn": (101, 201),
    "seq": (202, 302),
    "opening": (42,),
}

FINAL_SEED_SPEC = {
    "event": (539, 1539, 2539, 3539),
    "book": (281, 1281, 2281),
    "pressure": (9883, 10883, 11883),
    "scale": (7221, 8221, 9221),
    "side": (3364, 4364, 5364),
    "event_attn": (101, 201, 301, 401),
    "seq": (202, 302, 402, 502),
    "opening": (42, 43, 44, 45),
}


def _clear_cuda(device: torch.device):
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _train_expert_bundle(
    dataset: RawMemoryDataset,
    train_days: list[int],
    seed_spec: dict[str, tuple[int, ...]],
    device: torch.device,
    tag: str,
):
    """Train all 8 neural expert families strictly on train_days."""
    t0 = time.perf_counter()
    print(f"[{tag}] training EventNet {seed_spec['event']}...", flush=True)
    event_nets = train_event_nets(dataset, train_days, seed_spec["event"], device)
    print(f"[{tag}] training EventAttnNet {seed_spec['event_attn']}...", flush=True)
    evattn_nets = train_event_attn_nets(dataset, train_days, seed_spec["event_attn"], device)
    print(f"[{tag}] training IntradaySeqNet {seed_spec['seq']}...", flush=True)
    seq_nets = train_intraday_seq_nets(dataset, train_days, seed_spec["seq"], device)
    print(f"[{tag}] training BookNet {seed_spec['book']}...", flush=True)
    book_nets = train_book_nets(dataset, train_days, seed_spec["book"], device)
    print(f"[{tag}] training PressureNet {seed_spec['pressure']}...", flush=True)
    pressure_nets = train_pressure_nets(dataset, train_days, seed_spec["pressure"], device)
    print(f"[{tag}] training ScaleNet {seed_spec['scale']}...", flush=True)
    scale_nets = train_scale_nets(dataset, train_days, seed_spec["scale"], device)
    print(f"[{tag}] training SideNet {seed_spec['side']}...", flush=True)
    side_geo = quote_lattice_geometry(dataset, train_days)
    side_nets = train_side_nets(dataset, train_days, side_geo, seed_spec["side"], device)
    print(f"[{tag}] training OpeningPanel {seed_spec['opening']}...", flush=True)
    norm_mu, norm_sd, scale_ref = opening_norm_stats(dataset, train_days)
    peer_g = opening_peer_graph(dataset, train_days)
    open_panel = train_opening_panel(dataset, train_days, seed_spec["opening"], norm_mu, norm_sd, scale_ref, peer_g, device)
    elapsed = time.perf_counter() - t0
    print(f"[{tag}] all 8 expert families ready in {elapsed:.1f}s", flush=True)
    return {
        "event": event_nets,
        "event_attn": evattn_nets,
        "seq": seq_nets,
        "phase": book_nets,
        "pressure": pressure_nets,
        "bars": scale_nets,
        "side": side_nets,
        "opening": open_panel,
    }, elapsed


def _build_configs(weights_id: str, seed_spec: dict[str, tuple[int, ...]], cycle_shift: int, settlement_rate: float):
    base = {
        "model": "CompactEventModel",
        "weights_id": weights_id,
        "dims": 244,
        "phase_dim": 275,
        "pressure_dim": 131,
        "seq_dim": 125,
        "event_seeds": len(seed_spec["event"]),
        "book_seeds": len(seed_spec["book"]),
        "pressure_seeds": len(seed_spec["pressure"]),
        "scale_seeds": len(seed_spec["scale"]),
        "side_seeds": len(seed_spec["side"]),
        "event_attn_seeds": len(seed_spec["event_attn"]),
        "seq_seeds": len(seed_spec["seq"]),
        "opening_panel": True,
        "opening_seeds": len(seed_spec["opening"]),
        "tree_shape": [200, 5],
        "joint_graph": True,
        "law_active": [True, True, True],
        "side_stage_dim": 146,
        "stage_active": [True, True, True],
        "matured_skill_y3": True,
        "peer_settlement_y3": True,
        "settlement_rate": float(settlement_rate),
        "book_cycle_targets": [True, True, True],
        "cycle_shift": int(cycle_shift),
    }
    configs = []
    for target in range(3):
        cfg = dict(base)
        cfg["target"] = target
        configs.append(cfg)
    return configs


def _verify_reload_and_streaming(dataset: RawMemoryDataset, model_dir: Path, conf_dir: Path, device: torch.device):
    """Reload saved Model_0..2.pth with weights_only=True and verify causal streaming & reset determinism."""
    models = []
    for target in range(3):
        cfg = json.loads((conf_dir / f"Model_{target}.json").read_text())
        m = CompactEventModel(cfg).to(device)
        state = torch.load(model_dir / f"Model_{target}.pth", map_location=device, weights_only=True)
        m.load_state_dict(state, strict=True)
        m.eval()
        models.append(m)

    sample = dataset.grid(0)[:96].astype(np.float32)
    run1 = []
    for m in models:
        m.reset()
    with torch.no_grad():
        for frame in sample:
            x = torch.from_numpy(frame).to(device)
            preds = [m.predict(x.clone()) for m in models]
            for p in preds:
                if p.shape != (50, 1) or not torch.isfinite(p).all():
                    raise RuntimeError(f"Invalid streaming output shape/value: {p.shape}")
            run1.append(torch.cat(preds, dim=1).cpu().numpy())

    # Second pass after reset() must match first pass bit-for-bit (including stateful IntradaySeqNet!)
    run2 = []
    for m in models:
        m.reset()
    with torch.no_grad():
        for frame in sample:
            x = torch.from_numpy(frame).to(device)
            preds = [m.predict(x.clone()) for m in models]
            run2.append(torch.cat(preds, dim=1).cpu().numpy())

    max_reset_diff = float(np.max(np.abs(np.asarray(run1) - np.asarray(run2))))
    if max_reset_diff > 1e-6:
        raise RuntimeError(f"Reset reproducibility check failed: max_abs_diff={max_reset_diff}")

    shared = (models[0].day is models[1].day) and (models[1].day is models[2].day)
    if not shared:
        raise RuntimeError("Model heads failed to share a single LiveDay computation engine")

    del models
    _clear_cuda(device)
    return {"frames_checked": len(sample), "reset_max_abs_diff": max_reset_diff, "shared_live_day": shared}


def run(args):
    torch.set_num_threads(4)
    device = torch.device(args.device if (args.device != "cuda:0" or torch.cuda.is_available()) else "cpu")
    output: Path = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset = RawMemoryDataset(args.parquet)
    total_started = time.perf_counter()
    timings: dict[str, float] = {}

    all_train_days = list(range(16))
    y_by_day: dict[int, np.ndarray] = {d: dataset.labels(d) for d in all_train_days}

    # 1. Strict 4-fold day-block CV across ALL 16 training days 0..15 (memory only, zero test-day access)
    p_event_by_day: dict[int, np.ndarray] = {}
    p_evattn_by_day: dict[int, np.ndarray] = {}
    p_seq_by_day: dict[int, np.ndarray] = {}
    p_phase_by_day: dict[int, np.ndarray] = {}
    p_pressure_by_day: dict[int, np.ndarray] = {}
    p_bars_by_day: dict[int, np.ndarray] = {}
    fold_graph_by_day: dict[int, np.ndarray] = {}
    side_by_day: dict[int, np.ndarray] = {}
    law_by_day: dict[int, np.ndarray] = {}
    open_by_day: dict[int, np.ndarray] = {}

    cv_started = time.perf_counter()
    for fold_idx, val_blk in enumerate(CV_BLOCKS):
        tr_days = [d for d in all_train_days if d not in val_blk]
        tag = f"cv_fold_{fold_idx}_val_{val_blk[0]}_{val_blk[-1]}"
        fold_graph = basket_graph(dataset, tr_days)
        experts, fold_sec = _train_expert_bundle(dataset, tr_days, CV_SEED_SPEC, device, tag=tag)
        timings[f"{tag}_train"] = fold_sec
        inf_start = time.perf_counter()
        for d in val_blk:
            raw = dataset.grid(d)
            pe = infer_event_nets(experts["event"], raw, device)
            pea = infer_event_attn_nets(experts["event_attn"], raw, device)
            psq = infer_intraday_seq_nets(experts["seq"], raw, device)
            pp = infer_book_nets(experts["phase"], raw, device)
            pr = infer_pressure_nets(experts["pressure"], raw, device)
            pb = infer_scale_nets(experts["bars"], raw, device)
            ps, plaw = infer_side_nets(experts["side"], raw, device)
            po = infer_opening_panel(experts["opening"], raw, device)
            p_event_by_day[d] = pe
            p_evattn_by_day[d] = pea
            p_seq_by_day[d] = psq
            p_phase_by_day[d] = pp
            p_pressure_by_day[d] = pr
            p_bars_by_day[d] = pb
            side_by_day[d] = ps
            law_by_day[d] = plaw.astype(np.float16)
            open_by_day[d] = po
            fold_graph_by_day[d] = fold_graph
            print(f"[{tag}] OOF day={d} ready", flush=True)
        timings[f"{tag}_infer"] = time.perf_counter() - inf_start
        del experts
        _clear_cuda(device)
    timings["cv_4fold_total"] = time.perf_counter() - cv_started

    # Log 16-day OOF individual expert scores
    expert_oof_scores = {}
    for nm, dct in (
        ("EventNet", p_event_by_day),
        ("EventAttnNet", p_evattn_by_day),
        ("IntradaySeqNet", p_seq_by_day),
        ("BookNet", p_phase_by_day),
        ("PressureNet", p_pressure_by_day),
        ("ScaleNet", p_bars_by_day),
        ("SideNet", side_by_day),
    ):
        c = pooled_corr([dct[d] for d in all_train_days], [y_by_day[d] for d in all_train_days])
        expert_oof_scores[nm] = {"corr": c.tolist(), "score": weighted_score(c)}
    print("[cv_16d_experts]", json.dumps(expert_oof_scores, indent=2), flush=True)

    # 2. Fit all readout & residual stages strictly in memory via 4-fold 16-day CV
    readout_started = time.perf_counter()
    stage_reports: dict = {"cv_16d_experts": expert_oof_scores}

    graph_full = basket_graph(dataset, all_train_days)
    projectors_full = factor_projectors(dataset, all_train_days)
    settlement_rate, settlement_coeff, missing_row = compounded_settlement_geometry(dataset, all_train_days)
    spec_proj = spectral_projector(dataset, all_train_days)

    def get_feats(d: int) -> np.ndarray:
        return build_base_fields(
            dataset.grid(d),
            p_event_by_day[d],
            p_phase_by_day[d],
            p_pressure_by_day[d],
            p_bars_by_day[d],
            p_evattn_by_day[d],
            p_seq_by_day[d],
            side_by_day[d],
            open_by_day[d],
            fold_graph_by_day[d],
        )

    print("[readout] Stage 0: 8-expert 16-day OOF consensus self-distillation target...", flush=True)
    teacher_oof, stage_reports["oof_consensus_teacher"] = build_oof_consensus_teacher(
        all_train_days,
        p_event_by_day,
        p_phase_by_day,
        p_pressure_by_day,
        p_bars_by_day,
        p_evattn_by_day,
        p_seq_by_day,
        side_by_day,
        open_by_day,
        y_by_day,
    )
    print(" ", stage_reports["oof_consensus_teacher"], flush=True)

    print("[readout] Stage 1: linear readout (244 dims, all 8 expert families, 4-fold 16d CV)...", flush=True)
    w_rel, w_com, cur_preds, stage_reports["linear_readout"] = fit_linear_readout(
        all_train_days, get_feats, p_event_by_day, y_by_day, teacher_by_day=teacher_oof
    )
    print(" ", stage_reports["linear_readout"], flush=True)

    print("[readout] Stage 2: symmetric Y3 trees (200 x depth 5, 4-fold 16d CV)...", flush=True)
    tree_tables, cur_preds, stage_reports["y3_trees"] = fit_y3_trees(
        all_train_days, get_feats, p_event_by_day, cur_preds, y_by_day, projectors_full, device, teacher_by_day=teacher_oof
    )
    print(" ", stage_reports["y3_trees"], flush=True)

    del p_phase_by_day, p_pressure_by_day, p_bars_by_day, p_evattn_by_day, p_seq_by_day, fold_graph_by_day, teacher_oof
    gc.collect()

    print("[readout] Stage 3: CalibratedSide (4-fold 16d CV)...", flush=True)
    stage_params, cal_open_by_day, cur_preds, stage_reports["calibrated_side"] = fit_calibrated_side(
        all_train_days, open_by_day, side_by_day, cur_preds, y_by_day, spec_proj
    )
    print(" ", stage_reports["calibrated_side"], flush=True)

    print("[readout] Stage 4: side_law readout (4-fold 16d CV)...", flush=True)
    law_weights, cur_preds, stage_reports["side_law"] = fit_side_law(all_train_days, law_by_day, cur_preds, y_by_day)
    print(" ", stage_reports["side_law"], flush=True)
    del law_by_day, open_by_day
    gc.collect()

    print("[readout] Stage 5: matured_skill Y3 readout (4-fold 16d CV)...", flush=True)
    skill_weights, cur_preds, stage_reports["matured_skill"] = fit_matured_skill(
        all_train_days, dataset, p_event_by_day, cal_open_by_day, side_by_day, cur_preds, y_by_day
    )
    print(" ", stage_reports["matured_skill"], flush=True)

    print("[readout] Stage 6: book_cycle 20-tick periodic readout (4-fold 16d CV)...", flush=True)
    cycle_shift, cycle_market, cycle_stocks, cur_preds, stage_reports["book_cycle"] = fit_book_cycle(
        dataset, all_train_days, cur_preds, y_by_day
    )
    print(" ", stage_reports["book_cycle"], flush=True)

    print("[readout] Stage 7: peer_settlement Y3 readout (4-fold 16d CV)...", flush=True)
    settlement_maps, cur_preds, stage_reports["peer_settlement"] = fit_peer_settlement(
        all_train_days,
        dataset,
        cal_open_by_day,
        side_by_day,
        cur_preds,
        y_by_day,
        settlement_rate,
        settlement_coeff,
        missing_row,
    )
    print(" ", stage_reports["peer_settlement"], flush=True)

    print("[readout] Stage 8: partial_curve causal readout (embedded in state_dict, 4-fold 16d CV)...", flush=True)
    pc_market, pc_relative, pc_scale, pc_extra_market, pc_extra_relative, pc_report = fit_partial_curve_readout(
        all_train_days, dataset, cur_preds, y_by_day
    )
    stage_reports["partial_curve"] = pc_report
    print(" ", pc_report["per_target"], "final_16d_cv_score:", pc_report["final_16d_cv_score"], flush=True)
    timings["readouts_total"] = time.perf_counter() - readout_started

    del p_event_by_day, side_by_day, cal_open_by_day, cur_preds, y_by_day
    _clear_cuda(device)

    # 3. Train final multi-seed deployment experts on full training prefix 0..15
    final_seed_spec = dict(FINAL_SEED_SPEC)
    if args.opening_seeds is not None:
        final_seed_spec["opening"] = tuple(args.opening_seeds)
    final_experts, final_sec = _train_expert_bundle(dataset, all_train_days, final_seed_spec, device, tag="final_0_15")
    timings["final_experts_0_15"] = final_sec

    # 4. Pack ALL trained parameters & buffers into CompactEventModel state_dict (zero .npz sidecar)
    temp_configs = _build_configs("pending", final_seed_spec, cycle_shift, settlement_rate)
    model = CompactEventModel(temp_configs[0]).to("cpu")

    def _copy_list(dst_list, src_list):
        assert len(dst_list) == len(src_list)
        for dst, src in zip(dst_list, src_list):
            dst.load_state_dict({k: v.detach().cpu() for k, v in src.state_dict().items()})

    _copy_list(model.encoders, final_experts["event"])
    _copy_list(model.phases, final_experts["phase"])
    _copy_list(model.pressures, final_experts["pressure"])
    _copy_list(model.bar_nets, final_experts["bars"])
    _copy_list(model.event_attns, final_experts["event_attn"])
    _copy_list(model.intraday_seqs, final_experts["seq"])
    model.opening.load_state_dict({k: v.detach().cpu() for k, v in final_experts["opening"].state_dict().items()})
    model.stage.side.load_state_dict({k: v.detach().cpu() for k, v in final_experts["side"][0].state_dict().items()})
    _copy_list(model.more_sides, final_experts["side"][1:])
    del final_experts
    _clear_cuda(device)

    model.graph.copy_(torch.from_numpy(graph_full.astype(np.float64)))
    model.relative.copy_(torch.from_numpy(w_rel.astype(np.float32)))
    model.common.copy_(torch.from_numpy(w_com.astype(np.float32)))

    tf, tb, tl, tscale, tbias = tree_tables
    model.projectors.copy_(torch.from_numpy(projectors_full.astype(np.float32)))
    model.tree_features.copy_(torch.from_numpy(tf.astype(np.int64)))
    model.tree_borders.copy_(torch.from_numpy(tb.astype(np.float32)))
    model.tree_leaves.copy_(torch.from_numpy(tl.astype(np.float64)))
    model.tree_scale.fill_(float(tscale))
    model.tree_bias.fill_(float(tbias))

    for k, v in stage_params.items():
        getattr(model.stage, k).copy_(torch.from_numpy(v.astype(np.float32)))

    model.law_weights.copy_(torch.from_numpy(law_weights.astype(np.float32)))
    model.skill_weights.copy_(torch.from_numpy(skill_weights.astype(np.float32)))
    model.cycle_market.copy_(torch.from_numpy(cycle_market.astype(np.float64)))
    model.cycle_stocks.copy_(torch.from_numpy(cycle_stocks.astype(np.float64)))
    model.settlement_maps.copy_(torch.from_numpy(settlement_maps.astype(np.float64)))
    model.settlement_coeff.copy_(torch.from_numpy(settlement_coeff.astype(np.float64)))
    model.missing_row.copy_(torch.from_numpy(missing_row.astype(np.float16)))

    model.pc_market.copy_(torch.from_numpy(pc_market.astype(np.float64)))
    model.pc_relative.copy_(torch.from_numpy(pc_relative.astype(np.float64)))
    model.pc_partial_scale.fill_(float(pc_scale))
    model.pc_extra_market.copy_(torch.from_numpy(pc_extra_market.astype(np.float64)))
    model.pc_extra_relative.copy_(torch.from_numpy(pc_extra_relative.astype(np.float64)))

    state_dict = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    for k, v in state_dict.items():
        if not torch.isfinite(v.float()).all():
            raise RuntimeError(f"Non-finite tensor in packed state_dict: {k}")

    model_dir = output / "model"
    conf_dir = output / "conf"
    model_dir.mkdir(parents=True, exist_ok=True)
    conf_dir.mkdir(parents=True, exist_ok=True)

    for target in range(3):
        torch.save(state_dict, model_dir / f"Model_{target}.pth")
    weights_id = _sha256(model_dir / "Model_0.pth")
    configs = _build_configs(weights_id, final_seed_spec, cycle_shift, settlement_rate)
    for target, cfg in enumerate(configs):
        (conf_dir / f"Model_{target}.json").write_text(json.dumps(cfg) + "\n")

    # 5. Verify clean reload with weights_only=True & streaming determinism
    reload_check = _verify_reload_and_streaming(dataset, model_dir, conf_dir, device)
    timings["pipeline_total"] = time.perf_counter() - total_started

    partial_meta = {
        "training_dates": all_train_days,
        "storage": "state_dict_buffers_only",
        "extra_features": list(EXTRA_FEATURE_NAMES),
        **pc_report,
    }
    (output / "partial_curve.json").write_text(json.dumps(partial_meta, indent=2) + "\n")

    report = {
        "data": str(args.parquet.resolve()),
        "training_dates": all_train_days,
        "cv_blocks": [list(b) for b in CV_BLOCKS],
        "cv_seeds": {k: list(v) for k, v in CV_SEED_SPEC.items()},
        "final_seeds": {k: list(v) for k, v in final_seed_spec.items()},
        "weights_id": weights_id,
        "tensor_count": len(state_dict),
        "prediction_storage": "memory_only",
        "sidecar_npz_weights": None,
        "stages": stage_reports,
        "reload_check": reload_check,
        "timings_seconds": timings,
        "device": str(device),
        "cuda_device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
    }
    (output / "training_timing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"weights_id": weights_id, "tensor_count": len(state_dict), "timings_seconds": timings, "reload_check": reload_check}, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parquet", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--opening-seeds", type=int, nargs="+", default=None)
    run(cli.parse_args())
