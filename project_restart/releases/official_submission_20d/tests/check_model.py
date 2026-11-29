"""Behavioral checks for a real package; currently requires the missing trained model.

Each target must expose predict_batch(x[T,50,100]) as the reference batch path in
addition to the official reset()/predict() methods. This file is not a model.
"""
import argparse
from pathlib import Path
import sys

import numpy as np
import polars as pl
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from common import sha256, validate_commit, write_json
from official_evaluate import load_official


@torch.inference_mode()
def stream(models, x):
    for model in models:
        model.reset()
    output = []
    for tick in x:
        values = [m.predict(tick.clone()) for m in models]
        if any(v.shape != (50, 1) or not torch.isfinite(v).all() for v in values):
            raise ValueError('Nonfinite or incorrectly shaped output')
        output.append(torch.cat(values, dim=1).cpu().numpy())
    return np.stack(output)


def compare(a, b, name, tolerance=1e-4):
    if a.shape != b.shape or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f'{name}: invalid arrays')
    error = float(np.max(np.abs(a-b)))
    if error > tolerance:
        raise ValueError(f'{name}: maximum absolute difference {error} > {tolerance}')
    return {'status': 'PASS', 'max_abs_error': error, 'absolute_tolerance': tolerance}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--commit', type=Path, required=True)
    cli.add_argument('--official', type=Path, required=True)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--output', type=Path, required=True)
    cli.add_argument('--device', default='cuda:0')
    args = cli.parse_args()
    hashes = validate_commit(args.commit)
    evaluator = load_official(args.official)(str(args.data), str(args.commit), args.device)
    scan = pl.scan_parquet(args.data)
    names = scan.collect_schema().names()
    features = sorted((c for c in names if c.startswith('f')), key=lambda c: int(c[1:]))
    rng = np.random.default_rng(20261129)
    results = []
    for day in range(20):
        # Labels are not selected, passed or read anywhere in the prediction path.
        frame = scan.filter(pl.col('date') == day).sort('time', 'code').select(features).collect()
        x = torch.from_numpy(frame.to_numpy().astype(np.float32).reshape(-1, 50, 100)).to(args.device)
        full = stream(evaluator.models, x)
        record = {'date': day, 'rows': len(full)*50, 'checks': {}}
        batch = []
        for k, model in enumerate(evaluator.models):
            method = getattr(model, 'predict_batch', None)
            if method is None:
                raise ValueError(f'Model {k} has no independent batch reference path')
            model.reset()
            with torch.inference_mode():
                batch.append(method(x.clone()).detach().cpu().numpy())
        record['checks']['batch_stream'] = compare(np.concatenate(batch, axis=-1), full, 'batch_stream')
        cuts = sorted(set([1, len(x)//2, len(x)-1, *rng.integers(1, len(x), size=5).tolist()]))
        for cut in cuts:
            prefix = stream(evaluator.models, x[:cut])
            record['checks'][f'prefix_{cut}'] = compare(prefix, full[:cut], 'prefix')
        cut = len(x)//2
        changed = x.clone()
        changed[cut:] = torch.flip(changed[cut:], dims=[0])*-.73
        record['checks']['future_mutation'] = compare(stream(evaluator.models, changed)[:cut], full[:cut], 'future_mutation')
        # The previous run has intentionally polluted state with changed future features.
        record['checks']['reset_after_pollution'] = compare(stream(evaluator.models, x), full, 'reset_after_pollution')
        results.append(record)
        print('checked date', day, flush=True)
    write_json(args.output, {'status': 'BEHAVIORAL_CHECKS_PASS_REQUIRES_SEPARATE_PROVENANCE_AUDIT',
        'submission_file_sha256': hashes, 'official_evaluator_sha256': sha256(args.official),
        'dates': results, 'rows': sum(r['rows'] for r in results),
        'independent_environment': 'NOT_TESTED_BY_THIS_SCRIPT',
        'external_data_policy': 'PROHIBITED', 'external_data_used': None,
        'provenance_checks': 'REQUIRES_SEPARATE_AUDIT',
        'label_removal_isolation': 'Feature-only path checked; filesystem isolation requires a separate fresh-process run'})


if __name__ == '__main__':
    main()
