"""Run the byte-identical official Evaluator, recording its stream without changing it.

The observer writes predictions, timings and pooled unrounded statistics. Labels are
read only after evaluate() returns. This does not implement a substitute predictor.
"""
import argparse
import csv
from datetime import datetime, timedelta, timezone
import importlib.util
import json
from pathlib import Path
import threading
import time

import numpy as np
import polars as pl
import psutil
import torch

from common import score_statistics, sha256, sufficient_statistics, validate_commit, write_json


def load_official(path):
    spec = importlib.util.spec_from_file_location('unchanged_official_evaluator', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Evaluator


class Observer:
    def __init__(self, directory, device):
        self.directory, self.device = Path(directory), torch.device(device)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.day = -1
        self.files = []
        self.buffers = [[], [], []]
        self.latencies = []
        self.reset_counts = [0, 0, 0]
        self.started = None

    def sync(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def flush(self):
        lengths = list(map(len, self.buffers))
        if not max(lengths):
            return
        if len(set(lengths)) != 1:
            raise ValueError('Incomplete three-target tick sequence')
        array = np.stack([np.stack(values) for values in self.buffers], axis=-1)
        path = self.directory/f'prediction_sequence_{self.day:02d}.npy'
        np.save(path, array)
        self.files.append(path)
        self.buffers = [[], [], []]

    def attach(self, models):
        for label, model in enumerate(models):
            original_predict, original_reset = model.predict, model.reset

            def reset(*args, _label=label, _reset=original_reset, **kwargs):
                if _label == 0:
                    self.flush()
                    self.day += 1
                self.reset_counts[_label] += 1
                return _reset(*args, **kwargs)

            def predict(x, _label=label, _predict=original_predict):
                if _label == 0:
                    self.sync()
                    self.started = time.perf_counter_ns()
                output = _predict(x)
                if tuple(output.shape) != (50, 1) or not torch.isfinite(output).all():
                    raise ValueError('Invalid submission output')
                if _label == 2:
                    self.sync()
                    self.latencies.append((time.perf_counter_ns()-self.started)/1e6)
                # Includes capture overhead for targets 0/1 in the observed tick latency.
                self.buffers[_label].append(output[:, 0].detach().cpu().numpy().copy())
                return output

            model.reset, model.predict = reset, predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--official', type=Path, required=True)
    p.add_argument('--expected-evaluator-sha256', required=True)
    p.add_argument('--commit', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--prediction-dir', type=Path, required=True, help='Untracked scratch directory')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--dates', type=int, nargs='+')
    p.add_argument('--train-dates', type=int, nargs='+', required=True)
    p.add_argument('--threads', type=int, default=2)
    args = p.parse_args()
    if sha256(args.official) != args.expected_evaluator_sha256:
        raise ValueError('Official evaluator hash changed')
    weights = validate_commit(args.commit)
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    scan = pl.scan_parquet(args.data)
    available = scan.select(pl.col('date').unique().sort()).collect()['date'].to_list()
    dates = sorted(set(args.dates)) if args.dates is not None else available
    if not set(dates) <= set(available):
        raise ValueError('Evaluation dates do not exist')
    process = psutil.Process()
    stop = threading.Event()
    memory = []

    def sample():
        while not stop.wait(.02):
            memory.append(process.memory_info().rss)

    monitor = threading.Thread(target=sample, daemon=True)
    monitor.start()
    cuda = torch.device(args.device).type == 'cuda'
    if cuda:
        torch.cuda.init()
        torch.cuda.set_device(torch.device(args.device))
        torch.cuda.reset_peak_memory_stats(args.device)
    load_start = time.perf_counter()
    evaluator = load_official(args.official)(str(args.data), str(args.commit), args.device)
    load_seconds = time.perf_counter()-load_start
    observer = Observer(args.prediction_dir, args.device)
    observer.attach(evaluator.models)
    started_at = datetime.now(timezone(timedelta(hours=8))).isoformat()
    try:
        begin = time.perf_counter()
        official = evaluator.evaluate(args.dates)
        observer.sync()
        seconds = time.perf_counter()-begin
        observer.flush()
    finally:
        stop.set()
        monitor.join()
    if len(observer.files) != len(dates) or observer.reset_counts != [len(dates)]*3:
        raise ValueError('Unexpected day/reset counts')
    total = np.zeros((6, 3), dtype=np.float64)
    daily = []
    offset = 0
    for day, file in zip(dates, observer.files):
        truth = scan.filter(pl.col('date') == day).sort('time', 'code').select('y0', 'y1', 'y2').collect().to_numpy()
        predictions = np.load(file, mmap_mode='r')
        sums = sufficient_statistics(predictions, truth)
        total += sums
        ticks = len(predictions)
        latencies = np.asarray(observer.latencies[offset:offset+ticks])
        offset += ticks
        daily.append({'date': day, 'day_number': day+1, **score_statistics(sums),
                      'ticks': ticks, 'observed_tick_ms_mean': float(latencies.mean())})
    pooled = score_statistics(total)
    if args.dates is None and (pooled['rows'] != 4681350 or dates != list(range(20))):
        raise ValueError('Incomplete full-data evaluation')
    expected = {f'corr{k}': round(pooled[f'Y{k+1}'], 4) for k in range(3)}
    expected['score'] = pooled['score_official_4dp']
    if official != expected:
        raise ValueError(f'Observer disagrees with official score: {official} != {expected}')
    overlap = sorted(set(args.train_dates) & set(dates))
    scope = 'out_of_sample_by_date' if not overlap else 'mixed_train_and_validation' if overlap != dates else 'in_sample'
    write_json(args.output/'score.json', {'status': 'MEASURED', 'evaluation_started_at': started_at,
        'train_dates': args.train_dates, 'evaluation_dates': dates, 'scope': scope,
        'hidden_test_score': None, 'official': official, **pooled,
        'data_sha256': sha256(args.data), 'official_evaluator_sha256': sha256(args.official),
        'submission_file_sha256': weights})
    with (args.output/'daily_scores.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(daily[0]))
        writer.writeheader()
        writer.writerows(daily)
    latency = np.asarray(observer.latencies)
    resources = {'status': 'MEASURED', 'loading_seconds': load_seconds, 'official_evaluate_wall_seconds': seconds,
        'ticks': len(latency), 'all_three_targets_observed_tick_ms_mean': float(latency.mean()),
        'all_three_targets_observed_tick_ms_p95': float(np.percentile(latency, 95)),
        'all_three_targets_observed_tick_ms_p99': float(np.percentile(latency, 99)),
        'peak_process_rss_sampled_bytes': max(memory, default=process.memory_info().rss),
        'rss_sampling_interval_seconds': .02,
        'cuda_max_allocated_bytes': torch.cuda.max_memory_allocated(args.device) if cuda else 0,
        'cuda_max_reserved_bytes': torch.cuda.max_memory_reserved(args.device) if cuda else 0,
        'observer_overhead_included': True,
        'timing_note': 'Tick timing spans three model calls, synchronization, validation and capture of targets 0/1; excludes final target capture. Wall time includes data loading and official scoring.',
        'python_version': __import__('sys').version, 'torch_version': torch.__version__,
        'numpy_version': np.__version__, 'polars_version': pl.__version__,
        'device': args.device, 'threads': args.threads}
    write_json(args.output/'resource_benchmark.json', resources)
    np.save(args.prediction_dir/'tick_latency_ms.npy', latency)
    print(json.dumps(pooled, indent=2))


if __name__ == '__main__':
    main()
