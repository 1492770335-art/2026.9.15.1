"""Fit the cache-free causal readout from raw parquet rows in one process."""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import types

import numpy as np
import torch

from .raw_memory import RawMemoryDataset


# Selected during the chronological 8--15 training split.  Keeping the mask
# as source metadata lets a clean run fit coefficients without reading the
# previously generated weight file.
_MARKET_SUPPORT = np.zeros((20, 3), dtype=bool)
_MARKET_SUPPORT[[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 14, 15, 16, 18, 19], 1] = True
_RELATIVE_SUPPORT = np.zeros((20, 3), dtype=bool)
_RELATIVE_SUPPORT[[1, 2, 3, 7, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19], 1] = True
_RELATIVE_SUPPORT[[0, 1, 2, 3, 4, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 18, 19], 2] = True

_PARTIAL_SCALE = 1.5
_EXTRA_SHRINK = 2.0


def _load_commit(commit: Path, device: str):
    """Load the submission package without installing it as a Python package."""
    name = f"_tulin_commit_{abs(hash(str(commit.resolve())))}"
    package = types.ModuleType(name)
    package.__path__ = [str(commit)]
    sys.modules[name] = package
    spec = importlib.util.spec_from_file_location(
        f"{name}.network", commit / "network.py", submodule_search_locations=[str(commit)]
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load submission package: {commit}")
    network = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = network
    spec.loader.exec_module(network)
    models = []
    for target in range(3):
        config = json.loads((commit / "conf" / f"Model_{target}.json").read_text())
        model = getattr(network, config["model"])(config).to(device)
        state = torch.load(commit / "model" / f"Model_{target}.pth",
                           map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        models.append(model)
    return network, models


def _load_partial_curve(path: Path):
    name = f"_tulin_partial_curve_{abs(hash(str(path.resolve())))}"
    spec = importlib.util.spec_from_file_location(name, path / "partial_curve.py")
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load partial curve module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _fit(stats, support, ridge_scale=0.0008):
    weights = np.zeros((20, 3), dtype=np.float64)
    for target in range(3):
        columns = np.flatnonzero(support[:, target])
        if len(columns) == 0:
            continue
        gram = stats["gram"][np.ix_(columns, columns)]
        diagonal = np.diag(gram).clip(1e-8, None)
        regularizer = ridge_scale * diagonal + 1e-8
        rhs = stats["rhs"][columns, target]
        weights[columns, target] = np.linalg.solve(
            gram + np.diag(regularizer), rhs
        )
    return weights


def fit(parquet: Path, commit: Path, output: Path, device: str,
        days=range(8, 16)):
    """Fit both readouts while retaining only sufficient statistics in memory."""
    network, models = _load_commit(commit, device)
    partial_curve = _load_partial_curve(Path(__file__).parents[1] / "commit")
    network_partial = sys.modules.get(f"{network.__package__}.partial_curve")
    partial_modules = [partial_curve]
    if network_partial is not None and network_partial is not partial_curve:
        partial_modules.append(network_partial)

    # Suppress the existing readout while generating the training teacher.
    # The model still executes the same causal state updates on every frame.
    old_market = partial_curve._MARKET.copy()
    old_relative = partial_curve._RELATIVE.copy()
    old_partial_scale = partial_curve._PARTIAL_SCALE
    old_extra_market = partial_curve._EXTRA_MARKET.copy()
    old_extra_relative = partial_curve._EXTRA_RELATIVE.copy()
    base_market = old_market.copy()
    base_relative = old_relative.copy()
    for module in partial_modules:
        module._MARKET[...] = 0
        module._RELATIVE[...] = 0
        module._PARTIAL_SCALE = 0.0
        module._EXTRA_MARKET[...] = 0
        module._EXTRA_RELATIVE[...] = 0
    dataset = RawMemoryDataset(parquet)
    market_curve = partial_curve.PartialCurve()
    relative_curve = partial_curve.PartialCurve()
    market_stats = {"gram": np.zeros((20, 20)), "rhs": np.zeros((20, 3))}
    relative_stats = {"gram": np.zeros((20, 20)), "rhs": np.zeros((20, 3))}
    extra_stats = {
        "gram": np.zeros((3, 3)),
        "rhs": np.zeros((3, 3)),
        "market_cross": np.zeros((3, 20)),
        "relative_cross": np.zeros((3, 20)),
    }
    started = time.perf_counter()
    frames = 0
    try:
        for day in days:
            raw = dataset.grid(day).astype(np.float32, copy=False)
            labels = dataset.labels(day).astype(np.float64, copy=False)
            for model in models:
                model.reset()
            market_curve.reset()
            relative_curve.reset()
            for tick, frame in enumerate(raw):
                x = torch.from_numpy(frame).to(device)
                prediction = np.column_stack([
                    model.predict(x.clone())[:, 0].detach().cpu().numpy()
                    for model in models
                ]).astype(np.float64)
                market_x, _ = market_curve.features(frame, prediction)
                _, relative_x = relative_curve.features(frame, prediction)
                market_extra, _ = market_curve.extra_features()
                _, relative_extra = relative_curve.extra_features()
                market_design = np.broadcast_to(market_x, (prediction.shape[0], market_x.shape[0]))
                extra_x = np.concatenate((relative_extra, market_extra), axis=1)
                target = labels[tick] - prediction
                market_stats["gram"] += market_design.T @ market_design
                market_stats["rhs"] += market_design.T @ target
                relative_stats["gram"] += relative_x.T @ relative_x
                relative_stats["rhs"] += relative_x.T @ target
                extra_stats["gram"] += extra_x.T @ extra_x
                extra_stats["rhs"] += extra_x.T @ target
                extra_stats["market_cross"] += extra_x.T @ market_design
                extra_stats["relative_cross"] += extra_x.T @ relative_x
                frames += 1
            print(f"fit partial curve day={day} frames={len(raw)}", flush=True)
    finally:
        for module in partial_modules:
            module._MARKET[...] = old_market
            module._RELATIVE[...] = old_relative
            module._PARTIAL_SCALE = old_partial_scale
            module._EXTRA_MARKET[...] = old_extra_market
            module._EXTRA_RELATIVE[...] = old_extra_relative
        del network, models
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # The packaged base readout is the result of the preceding full 0--15
    # training pipeline.  This stage fits only the new causal increment from
    # the raw 8--15 rollout, preserving that frozen base exactly.
    market = base_market
    relative = base_relative
    extra_delta = extra_stats["market_cross"] @ market + extra_stats["relative_cross"] @ relative
    extra_rhs = extra_stats["rhs"] - _PARTIAL_SCALE * extra_delta
    extra_gram = extra_stats["gram"]
    extra_regularizer = .02 * np.diag(extra_gram).clip(1e-8, None) + 1e-8
    extra_coef = _EXTRA_SHRINK * np.linalg.solve(
        extra_gram + np.diag(extra_regularizer), extra_rhs[:, 2]
    )
    extra_market = np.zeros((1, 3), dtype=np.float64)
    extra_relative = np.zeros((2, 3), dtype=np.float64)
    extra_relative[:, 2] = extra_coef[:2]
    extra_market[0, 2] = extra_coef[2]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, market=market, relative=relative,
             partial_scale=np.array(_PARTIAL_SCALE),
             extra_market=extra_market, extra_relative=extra_relative)
    report = {
        "parquet": str(parquet.resolve()),
        "days": list(days),
        "frames": frames,
        "storage": "sufficient_statistics_only",
        "market_nonzero": int(np.count_nonzero(market)),
        "relative_nonzero": int(np.count_nonzero(relative)),
        "partial_scale": _PARTIAL_SCALE,
        "extra_shrink": _EXTRA_SHRINK,
        "extra_coefficients": extra_coef.tolist(),
        "seconds": time.perf_counter() - started,
        "device": device,
    }
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet", type=Path, required=True)
    parser.add_argument("--commit", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    fit(args.parquet, args.commit, args.output, args.device)
