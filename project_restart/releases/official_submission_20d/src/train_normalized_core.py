"""Rebuild previously selected normalized core components using original training functions."""
import argparse
from pathlib import Path
import sys
import gc

import torch

from common import sha256, write_json
from domestic_only_policy import install
from lazy_market import LazyMarketArray


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, required=True)
    args = cli.parse_args()
    repo = args.repo.resolve()
    status_path = repo/'project_restart/releases/official_submission_20d/results/normalized_core_training.json'
    write_json(status_path, {'status': 'RUNNING_ORIGINAL_NORMALIZED_COMPONENT_TRAINING',
        'train_dates': list(range(16)), 'final_model_ready': False, 'external_data_used': False})
    prior = repo/'local_runs/source_rebuild/causal_16d_best/src'
    install(prior)
    import experiment_y2_normalized_outer as outer
    import experiment_y2_generalization as norm
    import experiment_normalized_y0 as first
    import experiment_normalized_y1 as second
    import experiment_normalized_y2_huber as third
    import reproduce_restart_k16 as repro
    torch.set_num_threads(2)
    norm.OUT.mkdir(parents=True, exist_ok=True)
    norm.preprocess()
    source, market = outer.prepare()
    X, y, tick = norm.load_days(list(range(16)), normalized=True)
    market_x = LazyMarketArray(X)
    records = []
    for module, label, pattern in ((first, 0, 'normmarket_outer_s{seed}_y0.pth'),
                                   (second, 1, 'normmarket_outer_s{seed}.pth')):
        module.OUT.mkdir(parents=True, exist_ok=True)
        for seed in (42, 43, 44):
            path = module.OUT/pattern.format(seed=seed)
            model = (module.train(source, market, market_x, y, tick, seed, 4, path) if label == 0 else
                     module.train(source, market, market_x, y, tick, seed, path))
            records.append({'target': label, 'seed': seed, 'path': str(path.relative_to(prior)), 'sha256': sha256(path)})
            write_json(repo/'project_restart/releases/official_submission_20d/results/normalized_core_training.json',
                {'status': 'PARTIAL_CORE_TRAINING', 'train_dates': list(range(16)), 'records': records, 'final_model_ready': False})
            del model
            gc.collect()
            torch.cuda.empty_cache()
    del market_x
    gc.collect()
    third.OUT.mkdir(parents=True, exist_ok=True)
    for seed in (42, 43, 44):
        path = third.OUT/f'huber_outer_s{seed}.pth'
        model = third.train(source, X, y, tick, seed, path)
        records.append({'target': 2, 'seed': seed, 'path': str(path.relative_to(prior)), 'sha256': sha256(path)})
        del model
        gc.collect()
        torch.cuda.empty_cache()
    del X, y, tick
    gc.collect()
    # The original stack also consumes normalized MSE128/64 experts in earlier
    # routing/reference stages. Rebuild both original sizes, not only the final Huber arm.
    outer.OUT.mkdir(parents=True, exist_ok=True)
    outer.train(source)
    import json
    for record in json.loads((outer.OUT/'training.json').read_text()):
        path = Path(record['checkpoint'])
        records.append({'target': 2, 'seed': record['seed'], 'hidden': record['hidden'],
                        'path': str(path.relative_to(prior)), 'sha256': sha256(path)})
    write_json(status_path,
        {'status': 'SELECTED_NORMALIZED_CORE_COMPONENTS_TRAINED_NOT_FULL_CHAIN',
         'train_dates': list(range(16)), 'records': records, 'final_model_ready': False})


if __name__ == '__main__':
    main()
