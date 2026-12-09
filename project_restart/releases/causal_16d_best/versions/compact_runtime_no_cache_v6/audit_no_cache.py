"""Run the official evaluator while rejecting derived-cache and sidecar weight reads."""

import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys


def audit(data: Path, commit: Path, output: Path, device: str = "cuda:0"):
    data = data.resolve()
    commit = commit.resolve()
    accessed = set()

    def hook(event, args):
        if event != "open" or not args or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.fsdecode(args[0])).resolve()
        if "__pycache__" in path.parts:
            return
        if path == data:
            accessed.add(str(path))
            return
        if path.is_relative_to(commit):
            if path.suffix in {".npz", ".npy", ".pkl"}:
                raise RuntimeError(f"forbidden non-state_dict sidecar file in commit: {path}")
            accessed.add(str(path))
            return
        if path.suffix in {".npy", ".npz", ".pth", ".pt", ".pkl", ".parquet"}:
            raise RuntimeError(f"forbidden model input outside raw data and commit: {path}")

    sys.addaudithook(hook)
    root = Path(__file__).resolve().parents[5]
    evaluator_file = root / "project" / "project" / "script" / "evaluate.py"
    if not evaluator_file.is_file():
        evaluator_file = root / "project" / "script" / "evaluate.py"
    spec = importlib.util.spec_from_file_location("official_evaluate", evaluator_file)
    evaluator_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator_module)

    result = evaluator_module.Evaluator(str(data), str(commit), device).evaluate([16, 17, 18, 19])
    report = {
        "passed": True,
        "data": str(data),
        "commit": str(commit),
        "device": device,
        "score": result,
        "accessed_allowed_files": sorted(accessed),
        "derived_cache": "not read",
        "sidecar_npz_weights": "none",
    }
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--commit", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("cache_free_audit.json"))
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    audit(args.data, args.commit, args.output, args.device)
