"""Preserve the rebuilt public-only K16 as an intermediate reference, not the final best model."""
from pathlib import Path
import shutil


def main():
    release = Path(__file__).resolve().parents[1]
    repo = release.parents[2]
    source = repo/'local_runs/source_rebuild/causal_16d_best/src/artifacts/project_restart_k16_reproduction/commit_k16_routing'
    target = release/'intermediate/k16_16d/commit'
    for path in source.rglob('*'):
        if not path.is_file() or '__pycache__' in path.parts:
            continue
        dest = target/path.relative_to(source)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists() and dest.read_bytes() != path.read_bytes():
            raise ValueError('Intermediate package differs from rebuilt source: '+str(dest))
        shutil.copyfile(path, dest)
    (target/'description.md').write_text(
        '# Intermediate public-only K16 baseline\n\n'
        'This is the original three-seed nine-member GRU routing component, not settled_pair_rank_teacher_v1. '
        'Training uses public dates 0–15 only. Y1 uses three MarketGRU models trained four epochs; '
        'Y2 uses three MarketGRU models trained two epochs; Y3 uses three raw GRU models trained two epochs. '
        'Seeds are 42, 43, 44. Hidden width is 128, window length 16, AdamW learning rate and weight decay '
        'are 1e-4. Loss is MSE; gradient norm clip is 1. Three member predictions are averaged per target. '
        'Market features concatenate own values, current-tick mean and sample standard deviation. '
        'History uses left zero padding and is reset daily. Configurations and state_dict files follow the '
        'official interface; inference uses only current and past features and no external data, labels or network. '
        'Dependencies: PyTorch; the official evaluator additionally uses NumPy, Polars and tqdm. '
        'Actual resource use is recorded by official_evaluate.py. No final submission performance is claimed.\n',
        encoding='utf-8', newline='\n')
    print(target)


if __name__ == '__main__':
    main()
