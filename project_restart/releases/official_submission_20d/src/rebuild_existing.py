"""Rebuild existing released components from official data, in an isolated source copy.

No architecture, hyperparameter or blend changes. Missing dependencies raise errors;
there are no placeholder weights and no implicit external-data downloads.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import polars as pl

from common import sha256, write_json


def initialize(repo, run):
    original = repo/'project_restart/releases/causal_16d_best'
    isolated = run/'causal_16d_best'
    inventory = {}
    for path in original.rglob('*'):
        relative = path.relative_to(original)
        if any(part in {'__pycache__', 'artifacts', '.venv'} for part in relative.parts) or not path.is_file():
            continue
        target = isolated/relative
        digest = sha256(path)
        if target.exists():
            if sha256(target) != digest:
                raise ValueError(f'Isolated source changed: {relative}')
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
        inventory[relative.as_posix()] = digest
    write_json(run/'source_copy_manifest.json', inventory)
    return isolated


def cache(data, directory):
    digest = sha256(data)
    if digest != 'e03503ec4d519c043a5b95c4dd6684f25d2636dd00a1d015ba3128b1d7818556':
        raise ValueError('Dataset differs from official public data')
    directory.mkdir(parents=True, exist_ok=True)
    scan = pl.scan_parquet(data)
    fields = sorted((n for n in scan.collect_schema().names() if n.startswith('f')), key=lambda n: int(n[1:]))
    if [int(n[1:]) for n in fields] != list(range(100)):
        raise ValueError('Feature schema mismatch')
    entries = []
    for day in range(20):
        frame = scan.filter(pl.col('date') == day).sort('time', 'code').collect()
        codes = frame['code'].to_numpy().reshape(-1, 50)
        grid = frame['time'].to_numpy().reshape(-1, 50)
        if not (codes == np.arange(50)).all() or not (grid == np.arange(len(grid))[:, None]).all():
            raise ValueError('Unexpected complete stock grid')
        arrays = {'x': frame.select(fields).to_numpy().astype(np.float16).reshape(-1, 50, 100),
                  'y': frame.select('y0', 'y1', 'y2').to_numpy().astype(np.float32).reshape(-1, 50, 3),
                  'time': grid[:, 0]}
        for name, value in arrays.items():
            path = directory/f'day_{day:02d}_{name}.npy'
            if path.exists():
                if not np.array_equal(np.load(path, mmap_mode='r'), value):
                    raise ValueError('Existing cache content differs from official data')
            else:
                np.save(path, value)
        entries.append({'date': day, 'ticks': len(grid), 'rows': len(grid)*50})
        print(f'Prepared official day {day}: {len(grid)*50} rows', flush=True)
    write_json(directory/'source_rebuild_manifest.json', {'source_data_sha256': digest,
        'feature_order': fields, 'rows': sum(e['rows'] for e in entries), 'dates': entries,
        'note': 'Public data only; training entry points retain their original end-date cutoffs.'})


def legacy_layout(repo, isolated, data):
    """Recreate the released scripts' relative layout without changing original sources."""
    prior = isolated/'src'
    legacy = prior/'2026.9.15.1'
    copies = [(repo/'project_restart/src', legacy/'project_restart/src'),
              (repo/'project_restart/configs', legacy/'project_restart/configs'),
              (repo/'project_restart/experiments', legacy/'project_restart/experiments'),
              (repo/'project_restart/releases/turing_submission_v1', legacy/'project_restart/releases/turing_submission_v1'),
              (repo/'project/project', legacy/'project/project')]
    for source, dest in copies:
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(source, dest, ignore=shutil.ignore_patterns('__pycache__', 'data', '*.pyc'))
    for parent in (prior/'project/data', legacy/'project/project/data'):
        parent.mkdir(parents=True, exist_ok=True)
        target = parent/'public.parquet'
        if target.exists():
            if sha256(target) != sha256(data):
                raise ValueError('Legacy relative dataset path contains different data')
        else:
            # Same-volume hard link, read only by the original training code.
            try:
                os.link(data, target)
            except OSError:
                shutil.copyfile(data, target)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, required=True)
    cli.add_argument('--run-dir', type=Path, required=True)
    cli.add_argument('--data', type=Path, required=True)
    cli.add_argument('--stage', choices=['cache', 'backbone', 'pressure', 'spread', 'bar', 'factor', 'k16', 'normalized'], required=True)
    args = cli.parse_args()
    repo, run = args.repo.resolve(), args.run_dir.resolve()
    if not run.is_relative_to(repo) or run == repo:
        raise ValueError('Rebuild run directory must be a child of this checkout')
    isolated = initialize(repo, run)
    if args.stage == 'cache':
        cache(args.data.resolve(), isolated/'src/artifacts/joint_transformer/cache')
    else:
        if args.stage == 'k16':
            legacy_layout(repo, isolated, args.data.resolve())
        env = dict(os.environ, OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', POLARS_MAX_THREADS='2',
                   PYTHONIOENCODING='utf-8', CUBLAS_WORKSPACE_CONFIG=':4096:8')
        log = run/f'{args.stage}_16d.log'
        status_path = repo/'project_restart/releases/official_submission_20d/results/source_rebuild_status.json'
        component_record = status_path.parent/'source_rebuild_components'/f'{args.stage}.json'
        status = {'status': 'RUNNING_EXISTING_COMPONENT_16D', 'stage': args.stage,
            'started_at': datetime.now(timezone(timedelta(hours=8))).isoformat(),
            'train_dates': list(range(16)), 'architecture_changed': False,
            'upstream_source_copy_manifest_sha256': sha256(run/'source_copy_manifest.json'),
            'cache': 'COMPLETE_20_PUBLIC_DAYS', 'final_model_ready': False, 'final_score': None}
        write_json(status_path, status)
        started = time.perf_counter()
        domestic = [sys.executable, '-u', str(Path(__file__).with_name('execute_domestic.py').resolve()),
                    '--prior-src', str(isolated/'src'), '--script']
        command = ([sys.executable, '-u', str(Path(__file__).with_name('train_normalized_core.py').resolve()), '--repo', str(repo)] if args.stage == 'normalized' else
                   [*domestic, 'reproduce_restart_k16.py'] if args.stage == 'k16' else
                   [*domestic, 'train_release.py', 'backbone'] if args.stage == 'backbone' else
                   [sys.executable, '-u', str(Path(__file__).with_name('train_existing_component.py').resolve()),
                    '--prior-src', str(isolated/'src'), '--component', args.stage])
        with log.open('a', encoding='utf-8') as stream:
            process = subprocess.Popen(command, cwd=isolated/'src', env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end='', flush=True)
            code = process.wait()
        status.update(exit_code=code, elapsed_seconds=time.perf_counter()-started,
            finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
            status='COMPONENT_16D_COMPLETE' if code == 0 else 'COMPONENT_NEEDS_DEPENDENCY_REPAIR')
        directories = {'backbone': 'phase_future_book_v1', 'pressure': 'symmetric_pressure_network_v1',
                       'spread': 'pairwise_spread_decoder_v1', 'bar': 'shared_bar_gru_v1',
                       'factor': 'dynamic_factor_return_net_v1'}
        weight = (isolated/'src/artifacts/project_restart_generalization'/directories[args.stage]/'net_16.pth'
                  if args.stage in directories else None)
        if code == 0 and weight is not None:
            if not weight.is_file():
                raise FileNotFoundError('Training returned success but no backbone weight exists')
            status['weight_sha256'] = sha256(weight)
            status['weight_bytes'] = weight.stat().st_size
        if code == 0 and args.stage == 'k16':
            built = isolated/'src/artifacts/project_restart_k16_reproduction'
            status['checkpoint_sha256'] = {p.relative_to(built).as_posix(): sha256(p) for p in built.rglob('*.pth')}
        write_json(component_record, status)
        write_json(status_path, status)
        if code:
            raise SystemExit(code)


if __name__ == '__main__':
    main()
