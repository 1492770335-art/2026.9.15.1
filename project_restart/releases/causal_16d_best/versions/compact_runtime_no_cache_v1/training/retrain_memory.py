"""Train compact experts from parquet and retain rolling predictions in memory."""
from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path
import sys
import time

import torch

from .raw_memory import RawMemoryDataset, verify_against_cache


def _patch_raw_sources(dataset, modules):
    for module in modules:
        if hasattr(module, "grid"):
            module.grid = dataset.grid
        if hasattr(module, "labels"):
            module.labels = dataset.labels
        prior = getattr(module, "prior", None)
        if prior is not None:
            prior.labels = dataset.labels
            prior.grid = dataset.grid


def train_experts(args, dataset, source, output):
    sys.path.insert(0, str(source))
    os.environ.update(TULIN_RUN_DIR=str(args.run_dir), TULIN_PRIOR_SRC=str(source))
    import experiment_causal_return_basket_v1 as basket
    import experiment_endpoint_innovation_v1 as endpoint
    import experiment_quote_event_gru_v1 as event
    import experiment_phase_future_book_v1 as phase
    import experiment_pooled_price_impact_v1 as impact
    import experiment_factor_exposure_return_v1 as factor
    import experiment_multiscale_return_net_v1 as multiscale
    import experiment_book_spline_network_v1 as spline

    _patch_raw_sources(dataset, (basket, endpoint, event, phase, impact, factor, multiscale, spline))
    _patch_raw_sources(dataset, (event.inn, event.impact, event.base, phase.inn,
                                 phase.impact, phase.spline, factor.net, factor.opening))
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    timings = {}
    for name, module in (("event", event), ("phase", phase)):
        started = time.perf_counter()
        net = module.train(16, out=output) if name == "phase" else module.train(16)
        torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()},
                   output / f"{name}_net_16.pth")
        timings[name] = time.perf_counter() - started
        del net
        torch.cuda.empty_cache()
        gc.collect()
    return timings, (event, phase)


def rollout_in_memory(dataset, modules, output):
    event, phase = modules
    event_state = torch.load(output / "event_net_16.pth", map_location="cpu", weights_only=True)
    phase_state = torch.load(output / "phase_net_16.pth", map_location="cpu", weights_only=True)
    event_net = event.EventNet(109).cuda().eval()
    event_net.load_state_dict(event_state)
    phase_net = phase.BookNet(phase_state["current.0.weight"].shape[1]).cuda().eval()
    phase_net.load_state_dict(phase_state)
    started = time.perf_counter()
    checks = []
    for day in range(8, 16):
        raw = dataset.grid(day)
        event_side = event.infer(event_net, raw)
        phase_side = phase.infer(phase_net, raw)
        checks.append({
            "day": day,
            "frames": len(raw),
            "event_shape": list(event_side.shape),
            "phase_shape": list(phase_side.shape),
            "event_sum": float(event_side.astype("float64").sum()),
            "phase_sum": float(phase_side.astype("float64").sum()),
        })
        del event_side, phase_side
    elapsed = time.perf_counter() - started
    del event_net, phase_net, event_state, phase_state
    torch.cuda.empty_cache()
    gc.collect()
    return elapsed, checks


def run(args):
    dataset = RawMemoryDataset(args.parquet, args.reader_python)
    if args.verify_cache:
        verify_against_cache(dataset, args.verify_cache)
    source = args.run_dir / "prior_src"
    started = time.perf_counter()
    if args.reuse_experts:
        sys.path.insert(0, str(source))
        os.environ.update(TULIN_RUN_DIR=str(args.run_dir), TULIN_PRIOR_SRC=str(source))
        import experiment_quote_event_gru_v1 as event
        import experiment_phase_future_book_v1 as phase
        _patch_raw_sources(dataset, (event, phase, event.inn, phase.inn))
        timings, modules = {}, (event, phase)
    else:
        timings, modules = train_experts(args, dataset, source, args.output)
    training_elapsed = time.perf_counter() - started
    rollout_seconds, checks = rollout_in_memory(dataset, modules, args.output)
    timings["rolling_prediction_8_15"] = rollout_seconds
    timings["expert_total"] = training_elapsed
    timings["pipeline_total"] = training_elapsed + rollout_seconds
    report = {
        "data": str(args.parquet.resolve()),
        "days": list(range(16)),
        "prediction_storage": "memory_only",
        "intermediate_files": [],
        "rolling_checks": checks,
        "timings_seconds": timings,
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }
    (args.output / "training_timing.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run-dir", type=Path, required=True)
    cli.add_argument("--parquet", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reader-python", default="/home/xzr/miniconda3/bin/python")
    cli.add_argument("--verify-cache", type=Path)
    cli.add_argument("--reuse-experts", action="store_true")
    run(cli.parse_args())
