"""Check original training caches versus deployment transform and causal prefixes on all public days."""
from pathlib import Path
import sys
import numpy as np

from common import write_json


def main():
    release = Path(__file__).resolve().parents[1]
    repo = release.parents[2]
    prior = repo/'local_runs/source_rebuild/causal_16d_best/src'
    sys.path.insert(0, str(prior))
    import experiment_y2_generalization as norm
    import experiment_y2_normalized_outer as outer
    mu, sd = norm.global_stats()
    rng = np.random.default_rng(1826)
    records = []
    for day in range(20):
        raw = np.load(norm.CACHE/f'day_{day:02d}_x.npy')
        full = outer.transform(raw.reshape(-1, 100), mu, sd).reshape(raw.shape)
        record = {'date': day, 'rows': len(raw)*50, 'prefixes_exact': True, 'future_mutation_exact': True}
        if day < 16:
            cached = np.load(norm.OUT/f'normalized_days/day_{day:02d}_x.npy', mmap_mode='r')
            if not np.array_equal(cached, full):
                raise ValueError(f'Original train/inference normalization mismatch on date {day}')
            record['training_cache_exact'] = True
        cuts = sorted(set([1, 16, *rng.integers(17, len(raw), size=3).tolist()]))
        for cut in cuts:
            prefix = outer.transform(raw[:cut].reshape(-1, 100), mu, sd).reshape(-1, 50, 100)
            if not np.array_equal(prefix, full[:cut]):
                raise ValueError(f'Normalization prefix mismatch on date {day}')
        cut = len(raw)//2
        changed = raw.copy()
        changed[cut:, :, :83] *= -.75
        mutated = outer.transform(changed.reshape(-1, 100), mu, sd).reshape(raw.shape)
        if not np.array_equal(mutated[:cut], full[:cut]):
            raise ValueError('Future mutation affected normalization')
        records.append(record)
        print('Normalized inputs checked', day, flush=True)
    write_json(release/'results/normalized_input_correctness.json', {
        'status': 'PASS_INPUT_PREPROCESSING_ONLY', 'rows': sum(r['rows'] for r in records),
        'initial_statistics_dates': list(range(4)), 'daily': records, 'final_model_validated': False})


if __name__ == '__main__':
    main()
