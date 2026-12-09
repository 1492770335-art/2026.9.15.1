"""End-to-end cache-free training of CompactEventModel from raw competition parquet."""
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
    train_event_net,
    infer_event_net,
    train_book_net,
    infer_book_net,
    train_pressure_net,
    infer_pressure_net,
    train_scale_net,
    infer_scale_net,
    train_side_net,
    infer_side_net,
    train_opening_panel,
    infer_opening_panel,
)
from .readouts import (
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
)


ROLLING_FOLDS = (
    (8, (8, 9, 10, 11)),
    (12, (12, 13)),
    (14, (14, 15)),
)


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


def _train_fold_experts(
    dataset: RawMemoryDataset,
    end: int,
    opening_seeds: tuple[int, ...],
    device: torch.device,
    reuse_opening=None,
):
    """Train all six neural expert families strictly on days 0..end-1."""
    t0 = time.perf_counter()
    print(f"[fold end={end}] training EventNet...", flush=True)
    event_net = train_event_net(dataset, end, device)
    print(f"[fold end={end}] training BookNet...", flush=True)
    book_net = train_book_net(dataset, end, device)
    print(f"[fold end={end}] training PressureNet...", flush=True)
    pressure_net = train_pressure_net(dataset, end, device)
    print(f"[fold end={end}] training ScaleNet...", flush=True)
    scale_net = train_scale_net(dataset, end, device)
    print(f"[fold end={end}] training SideNet...", flush=True)
    side_geo = quote_lattice_geometry(dataset, end)
    side_net = train_side_net(dataset, end, side_geo, device)
    if reuse_opening is not None:
        open_panel = reuse_opening
        print(f"[fold end={end}] reusing strictly earlier OpeningPanel (0..11) for rolling fold", flush=True)
    else:
        print(f"[fold end={end}] training OpeningPanel (seeds={opening_seeds})...", flush=True)
        norm_mu, norm_sd, scale_ref = opening_norm_stats(dataset, end)
        peer_g = opening_peer_graph(dataset, end)
        open_panel = train_opening_panel(dataset, end, opening_seeds, norm_mu, norm_sd, scale_ref, peer_g, device)
    elapsed = time.perf_counter() - t0
    print(f"[fold end={end}] all 6 expert families ready in {elapsed:.1f}s", flush=True)
    return {
        "event": event_net,
        "phase": book_net,
        "pressure": pressure_net,
        "bars": scale_net,
        "side": side_net,
        "opening": open_panel,
    }, elapsed


def _build_configs(weights_id: str, opening_seeds: int, cycle_shift: int, settlement_rate: float):
    base = {
        "model": "CompactEventModel",
        "weights_id": weights_id,
        "dims": 217,
        "phase_dim": 275,
        "pressure_dim": 131,
        "opening_panel": True,
        "opening_seeds": opening_seeds,
        "tree_shape": [160, 5],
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
    """Reload saved Model_0..2.pth with weights_only=True and verify causal streaming & reset."""
    models = []
    for target in range(3):
        cfg = json.loads((conf_dir / f"Model_{target}.json").read_text())
        m = CompactEventModel(cfg).to(device)
        state = torch.load(model_dir / f"Model_{target}.pth", map_location=device, weights_only=True)
        m.load_state_dict(state, strict=True)
        m.eval()
        models.append(m)

    sample = dataset.grid(0)[:64].astype(np.float32)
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

    # Second pass after reset() must match first pass bit-for-bit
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

    # Confirm all 3 models share one LiveDay instance (same weights_id)
    shared = (models[0].day is models[1].day) and (models[1].day is models[2].day)
    if not shared:
        raise RuntimeError("Model heads failed to share a single LiveDay computation engine")

    del models
    _clear_cuda(device)
    return {"frames_checked": len(sample), "reset_max_abs_diff": max_reset_diff, "shared_live_day": shared}


def run(args):
    torch.set_num_threads(2)
    device = torch.device(args.device if (args.device != "cuda:0" or torch.cuda.is_available()) else "cpu")
    output: Path = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    dataset = RawMemoryDataset(args.parquet)
    total_started = time.perf_counter()
    timings: dict[str, float] = {}

    # Cross-sectional basket graph & projectors fitted strictly on days 0..7 (before rolling days 8..15)
    graph = basket_graph(dataset, 8)
    projectors = factor_projectors(dataset, 8)
    settlement_rate, settlement_coeff, missing_row = compounded_settlement_geometry(dataset, 8)

    # 1. Chronological out-of-sample rolling predictions on days 8..15 (memory only)
    roll_days = list(range(8, 16))
    p_event_by_day: dict[int, np.ndarray] = {}
    p_phase_by_day: dict[int, np.ndarray] = {}
    p_pressure_by_day: dict[int, np.ndarray] = {}
    p_bars_by_day: dict[int, np.ndarray] = {}
    feats_by_day: dict[int, np.ndarray] = {}
    side_by_day: dict[int, np.ndarray] = {}
    law_by_day: dict[int, np.ndarray] = {}
    open_by_day: dict[int, np.ndarray] = {}
    y_by_day: dict[int, np.ndarray] = {d: dataset.labels(d) for d in roll_days}

    roll_started = time.perf_counter()
    opening_end12 = None
    for end, val_days in ROLLING_FOLDS:
        reuse_open = opening_end12 if end == 14 else None
        experts, fold_sec = _train_fold_experts(dataset, end, opening_seeds=(42,), device=device, reuse_opening=reuse_open)
        if end == 12:
            opening_end12 = experts["opening"]
        timings[f"rolling_fold_end_{end}_train"] = fold_sec
        inf_start = time.perf_counter()
        for d in val_days:
            raw = dataset.grid(d)
            pe = infer_event_net(experts["event"], raw, device)
            pp = infer_book_net(experts["phase"], raw, device)
            pr = infer_pressure_net(experts["pressure"], raw, device)
            pb = infer_scale_net(experts["bars"], raw, device)
            ps, plaw = infer_side_net(experts["side"], raw, device)
            po = infer_opening_panel(experts["opening"], raw, device)
            p_event_by_day[d] = pe
            p_phase_by_day[d] = pp
            p_pressure_by_day[d] = pr
            p_bars_by_day[d] = pb
            feats_by_day[d] = build_base_fields(raw, pe, pp, pr, pb, po, graph)
            side_by_day[d] = ps
            law_by_day[d] = plaw
            open_by_day[d] = po
            print(f"[fold end={end}] rolling OOF day={d} ready", flush=True)
        timings[f"rolling_fold_end_{end}_infer"] = time.perf_counter() - inf_start
        if end == 12:
            experts.pop("opening", None)
        del experts
        _clear_cuda(device)
    del opening_end12
    _clear_cuda(device)
    timings["rolling_total"] = time.perf_counter() - roll_started

    # 2. Fit all readout and residual stages strictly in memory on rolling OOF days 8..15
    readout_started = time.perf_counter()
    stage_reports = {}

    print("[readout] Stage 0: 6-expert OOF consensus self-distillation target...", flush=True)
    teacher_oof, stage_reports["oof_consensus_teacher"] = build_oof_consensus_teacher(
        roll_days, p_event_by_day, p_phase_by_day, p_pressure_by_day, p_bars_by_day, side_by_day, open_by_day, y_by_day
    )
    print(" ", stage_reports["oof_consensus_teacher"], flush=True)
    del p_phase_by_day, p_pressure_by_day, p_bars_by_day
    gc.collect()

    print("[readout] Stage 1: linear readout (217 dims, day-balanced + self-distilled)...", flush=True)
    w_rel, w_com, cur_preds, stage_reports["linear_readout"] = fit_linear_readout(
        roll_days, feats_by_day, p_event_by_day, y_by_day, teacher_by_day=teacher_oof
    )
    print(" ", stage_reports["linear_readout"], flush=True)

    print("[readout] Stage 2: symmetric Y3 trees (160 x depth 5, self-distilled)...", flush=True)
    tree_tables, cur_preds, stage_reports["y3_trees"] = fit_y3_trees(
        roll_days, feats_by_day, p_event_by_day, cur_preds, y_by_day, projectors, device, teacher_by_day=teacher_oof
    )
    print(" ", stage_reports["y3_trees"], flush=True)

    # Free large 217-dim feature matrices and temporary consensus teacher
    del feats_by_day, teacher_oof
    gc.collect()

    print("[readout] Stage 3: CalibratedSide (opening spectral mix + refine)...", flush=True)
    spec_proj = spectral_projector(dataset, 16)
    stage_params, cal_open_by_day, cur_preds, stage_reports["calibrated_side"] = fit_calibrated_side(
        roll_days, open_by_day, side_by_day, cur_preds, y_by_day, spec_proj
    )
    print(" ", stage_reports["calibrated_side"], flush=True)

    print("[readout] Stage 4: side_law readout...", flush=True)
    law_weights, cur_preds, stage_reports["side_law"] = fit_side_law(roll_days, law_by_day, cur_preds, y_by_day)
    print(" ", stage_reports["side_law"], flush=True)

    print("[readout] Stage 5: matured_skill Y3 readout...", flush=True)
    skill_weights, cur_preds, stage_reports["matured_skill"] = fit_matured_skill(
        roll_days, dataset, p_event_by_day, cal_open_by_day, side_by_day, cur_preds, y_by_day
    )
    print(" ", stage_reports["matured_skill"], flush=True)

    print("[readout] Stage 6: book_cycle 20-tick periodic readout...", flush=True)
    cycle_shift, cycle_market, cycle_stocks, cur_preds, stage_reports["book_cycle"] = fit_book_cycle(
        dataset, roll_days, cur_preds, y_by_day, train_end=16
    )
    print(" ", stage_reports["book_cycle"], flush=True)

    print("[readout] Stage 7: peer_settlement Y3 readout...", flush=True)
    settlement_maps, cur_preds, stage_reports["peer_settlement"] = fit_peer_settlement(
        roll_days,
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

    print("[readout] Stage 8: partial_curve causal readout (embedded in state_dict)...", flush=True)
    pc_market, pc_relative, pc_scale, pc_extra_market, pc_extra_relative, pc_report = fit_partial_curve_readout(
        roll_days, dataset, cur_preds, y_by_day
    )
    stage_reports["partial_curve"] = pc_report
    print(" ", pc_report["per_target"], flush=True)
    timings["readouts_total"] = time.perf_counter() - readout_started

    del p_event_by_day, side_by_day, law_by_day, open_by_day, cal_open_by_day, cur_preds, y_by_day
    _clear_cuda(device)

    # 3. Train final deployment experts on full training prefix 0..15 (with 3-seed OpeningPanel)
    opening_seeds = tuple(args.opening_seeds)
    final_experts, final_sec = _train_fold_experts(dataset, 16, opening_seeds=opening_seeds, device=device)
    timings["final_experts_0_15"] = final_sec

    # 4. Pack ALL trained parameters & buffers into CompactEventModel state_dict (zero .npz sidecar)
    temp_configs = _build_configs("pending", len(opening_seeds), cycle_shift, settlement_rate)
    model = CompactEventModel(temp_configs[0]).to("cpu")
    model.encoder.load_state_dict({k: v.detach().cpu() for k, v in final_experts["event"].state_dict().items()})
    model.phase.load_state_dict({k: v.detach().cpu() for k, v in final_experts["phase"].state_dict().items()})
    model.pressure.load_state_dict({k: v.detach().cpu() for k, v in final_experts["pressure"].state_dict().items()})
    model.bars.load_state_dict({k: v.detach().cpu() for k, v in final_experts["bars"].state_dict().items()})
    model.opening.load_state_dict({k: v.detach().cpu() for k, v in final_experts["opening"].state_dict().items()})
    model.stage.side.load_state_dict({k: v.detach().cpu() for k, v in final_experts["side"].state_dict().items()})
    del final_experts
    _clear_cuda(device)

    model.graph.copy_(torch.from_numpy(graph.astype(np.float64)))
    model.relative.copy_(torch.from_numpy(w_rel.astype(np.float32)))
    model.common.copy_(torch.from_numpy(w_com.astype(np.float32)))

    tf, tb, tl, tscale, tbias = tree_tables
    model.projectors.copy_(torch.from_numpy(projectors.astype(np.float32)))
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
    configs = _build_configs(weights_id, len(opening_seeds), cycle_shift, settlement_rate)
    for target, cfg in enumerate(configs):
        (conf_dir / f"Model_{target}.json").write_text(json.dumps(cfg) + "\n")

    # 5. Verify clean reload with weights_only=True & streaming determinism
    reload_check = _verify_reload_and_streaming(dataset, model_dir, conf_dir, device)
    timings["pipeline_total"] = time.perf_counter() - total_started

    partial_meta = {
        "training_dates": roll_days,
        "storage": "state_dict_buffers_only",
        "extra_features": list(EXTRA_FEATURE_NAMES),
        **pc_report,
    }
    (output / "partial_curve.json").write_text(json.dumps(partial_meta, indent=2) + "\n")

    report = {
        "data": str(args.parquet.resolve()),
        "training_dates": list(range(16)),
        "rolling_oof_dates": roll_days,
        "opening_seeds": list(opening_seeds),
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
    cli.add_argument("--opening-seeds", type=int, nargs="+", default=[42, 43, 44])
    run(cli.parse_args())
