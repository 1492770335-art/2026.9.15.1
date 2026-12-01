"""Refit the three Y3 stage choices from raw parquet days in one process.

The evaluator below mirrors the competition interface but receives arrays from
``RawMemoryDataset``.  It keeps all daily predictions in dictionaries and writes
only the final timing and selection report.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

from .raw_memory import RawMemoryDataset


def load_models(commit: Path, device: str):
    name = f"_memory_submission_{abs(hash(str(commit)))}"
    spec = importlib.util.spec_from_file_location(
        name, commit / "network.py", submodule_search_locations=[str(commit)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    models = []
    for target in range(3):
        config = json.loads((commit / "conf" / f"Model_{target}.json").read_text())
        model = getattr(module, config["model"])(config).to(device)
        state = torch.load(commit / "model" / f"Model_{target}.pth",
                           map_location=device, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        models.append(model)
    return models


@torch.no_grad()
def predict_days(dataset, commit: Path, days, device: str):
    models = load_models(commit, device)
    output = {}
    for day in days:
        raw, labels = dataset.load_day(day)
        x = torch.from_numpy(raw.astype(np.float32)).to(device)
        for model in models:
            model.reset()
        prediction = np.empty((len(x), 50, 3), dtype=np.float64)
        for tick, frame in enumerate(x):
            for target, model in enumerate(models):
                prediction[tick, :, target] = model.predict(frame.clone())[:, 0].cpu().numpy()
        output[day] = (prediction, labels.astype(np.float64))
        print(commit.name, "day", day, "ready", flush=True)
    return output


def corr(prediction, labels):
    p = prediction.reshape(-1, 3)
    y = labels.reshape(-1, 3)
    return np.array([np.corrcoef(p[:, j], y[:, j])[0, 1] for j in range(3)])


def fit_stage(base, stage, labels, train_days, test_days):
    """Fit a scalar readout for a stage on one forward split."""
    x = np.concatenate([(stage[d] - base[d]).reshape(-1, 3) for d in train_days])
    y = np.concatenate([labels[d].reshape(-1, 3) - base[d].reshape(-1, 3) for d in train_days])
    beta = (x * y).sum(0) / (x * x).sum(0).clip(1e-12)
    test_base = np.concatenate([base[d] for d in test_days])
    test_delta = np.concatenate([stage[d] - base[d] for d in test_days])
    truth = np.concatenate([labels[d] for d in test_days])
    choices = []
    for strength in (0., .25, .5, 1.):
        choices.append(corr(test_base + strength * test_delta * beta, truth))
    return beta, np.asarray(choices)


def run(args):
    dataset = RawMemoryDataset(args.parquet, args.reader_python)
    days = tuple(range(8, 16))
    started = time.perf_counter()
    reports = {}
    loaded = {}
    for name, path in args.commit:
        loaded[name] = predict_days(dataset, Path(path), days, args.device)
    labels = {d: loaded[next(iter(loaded))][d][1] for d in days}
    base = {d: loaded["base"][d][0] for d in days}
    for name in ("matured_skill", "peer_settlement", "book_cycle"):
        stage = {d: loaded[name][d][0] for d in days}
        folds = []
        for train_end, test_days in ((12, (12, 13)), (14, (14, 15))):
            beta, scores = fit_stage(base, stage, labels, range(8, train_end), test_days)
            folds.append({"beta": beta.tolist(), "strengths": [0., .25, .5, 1.],
                          "corr": scores.tolist()})
        reports[name] = {"folds": folds}
    timing = time.perf_counter() - started
    result = {"prediction_storage": "memory_only", "days": list(days),
              "stages": reports, "elapsed_seconds": timing,
              "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--parquet", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--reader-python", default="/home/xzr/miniconda3/bin/python")
    cli.add_argument("--device", default="cuda:0")
    cli.add_argument("--commit", nargs=2, action="append", metavar=("NAME", "PATH"), required=True)
    run(cli.parse_args())
