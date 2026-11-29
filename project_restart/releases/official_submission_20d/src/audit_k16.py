"""Full-row independent batch comparison plus explicit causal checks of the intermediate K16."""
import argparse
from pathlib import Path
import sys
import time

import numpy as np
import polars as pl
import torch

from common import validate_commit, write_json
from official_evaluate import load_official


@torch.inference_mode()
def stream(models, x):
    for model in models:
        model.reset()
    return np.stack([torch.cat([m.predict(t.clone()) for m in models], 1).cpu().numpy() for t in x])


@torch.inference_mode()
def batch(models, raw, device, chunk=50):
    own = raw.astype(np.float32).reshape(-1, 100)
    grid = own.reshape(-1, 50, 100)
    # Match the deployed float32 reduction exactly; the training NumPy reduction
    # has small rounding differences that TF32 GRU arithmetic can amplify.
    gpu = torch.from_numpy(grid).to(device)
    mean = np.stack([current.mean(0).cpu().numpy() for current in gpu])
    std = np.stack([current.std(0).cpu().numpy() for current in gpu])
    ticks = np.repeat(np.arange(len(grid)), 50)
    output = np.empty((len(own), 3), dtype=np.float32)
    for k, model in enumerate(models):
        market = model.members[0].gru.input_size == 300
        for begin in range(0, len(own), chunk):
            ids = np.arange(begin, min(begin+chunk, len(own)))
            source = ids[:, None]-(np.arange(15, -1, -1)[None, :]*50)
            valid = np.arange(16)[None, :] >= (16-np.minimum(16, ticks[ids]+1))[:, None]
            source = source.clip(0, len(own)-1)
            x = own[source]
            if market:
                x = np.concatenate((x, mean[source//50], std[source//50]), -1)
            x[~valid] = 0
            valid_count = len(x)
            # The final short cuDNN batch can select a different precision path.
            # Pad with independent duplicate rows; predictions of real rows do
            # not interact across the batch dimension in these per-stock GRUs.
            if valid_count < chunk:
                x = np.concatenate((x, np.repeat(x[-1:], chunk-valid_count, axis=0)), axis=0)
            tensor = torch.from_numpy(x).to(device)
            output[ids, k] = torch.stack([member(tensor) for member in model.members]).mean(0)[:valid_count, 0].cpu().numpy()
    return output.reshape(-1, 50, 3)


def maximum(a, b):
    error = float(np.max(np.abs(a-b)))
    if not np.isfinite(a).all() or error > 1e-4:
        raise ValueError(f'Prediction mismatch/nonfinite: {error}')
    return error


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, required=True)
    cli.add_argument('--dates', nargs='+', type=int, default=list(range(20)))
    args = cli.parse_args()
    repo = args.repo.resolve()
    release = repo/'project_restart/releases/official_submission_20d'
    directory = release/'intermediate/k16_16d/commit'
    scratch = repo/'local_runs/k16_full20_predictions'
    cache = repo/'local_runs/source_rebuild/causal_16d_best/src/artifacts/joint_transformer/cache'
    torch.set_num_threads(2)
    models = load_official(release/'src/official_original/evaluate.py')('', str(directory), 'cuda:0').models
    daily, total_rows = [], 0
    rng = np.random.default_rng(20261129)
    for day in args.dates:
        raw = np.load(cache/f'day_{day:02d}_x.npy')
        expected = np.load(scratch/f'prediction_sequence_{day:02d}.npy', mmap_mode='r')
        prediction = batch(models, raw, 'cuda:0')
        row = {'date': day, 'rows': len(raw)*50, 'full_batch_stream_max_abs': maximum(prediction, expected)}
        # Causal/reset tests use explicit short prefixes; whole-day batch comparison above covers all rows.
        cuts = sorted(set([1, 16, *rng.integers(17, 257, size=3).tolist()]))
        row['prefix_max_abs'] = {str(c): maximum(stream(models, torch.from_numpy(raw[:c].astype(np.float32)).cuda()), expected[:c]) for c in cuts}
        x = torch.from_numpy(raw[:300].astype(np.float32)).cuda()
        changed = x.clone()
        changed[150:] = torch.flip(changed[150:], dims=[0])*-.81
        row['future_mutation_max_abs'] = maximum(stream(models, changed)[:150], expected[:150])
        row['reset_after_pollution_max_abs'] = maximum(stream(models, x), expected[:300])
        daily.append(row)
        total_rows += len(raw)*50
        print('K16 audited day', day, row['full_batch_stream_max_abs'], flush=True)
    if args.dates == list(range(20)) and total_rows != 4681350:
        raise ValueError('Incomplete row coverage')
    write_json(release/('results/k16_correctness.json' if args.dates == list(range(20)) else 'results/k16_correctness_subset.json'), {
        'status': 'INTERMEDIATE_K16_BEHAVIORAL_CHECKS_PASS', 'rows': total_rows,
        'submission_file_sha256': validate_commit(directory), 'daily': daily,
        'label_input': 'Neither labels nor parquet are read by this audit; only feature arrays are loaded.',
        'cross_day_reset': 'Each day tested after a different day or mutated prefix.',
        'final_best_model_validated': False,
        'batch_execution_rows': 50,
        'numerical_execution_note': 'Whole-day windows constructed independently, then executed with official per-tick batch size and identical float32 reductions. Larger cuDNN batches remain numerically inconsistent at 1e-4 and are not approved for deployment.',
        'independent_environment': 'Fresh process with submission-local source; not a separate installed environment.'})


if __name__ == '__main__':
    main()
