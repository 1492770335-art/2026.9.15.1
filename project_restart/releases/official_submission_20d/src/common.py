"""Release evidence helpers. Never substitute scores or missing model weights."""
import hashlib
import json
from pathlib import Path

import numpy as np


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8', newline='\n')


def sufficient_statistics(prediction, truth):
    p, y = (np.asarray(v, dtype=np.float64).reshape(-1, 3) for v in (prediction, truth))
    if p.shape != y.shape or not len(p) or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('Predictions and labels must be finite, aligned and nonempty')
    return np.stack((np.full(3, len(y)), p.sum(0), y.sum(0), (p*p).sum(0), (y*y).sum(0), (p*y).sum(0)))


def score_statistics(sums):
    n, p, y, pp, yy, py = np.asarray(sums, dtype=np.float64)
    den = np.sqrt(np.maximum(pp-p*p/n, 0)*np.maximum(yy-y*y/n, 0))
    if (den == 0).any() or not np.isfinite(den).all():
        raise ValueError('Undefined Pearson correlation')
    corr = (py-p*y/n)/den
    score = float(corr @ np.array([.2, .3, .5]))
    return {'rows': int(n[0]), 'Y1': float(corr[0]), 'Y2': float(corr[1]), 'Y3': float(corr[2]),
            'score_unrounded': score, 'score_official_4dp': round(score, 4)}


def validate_commit(directory):
    directory = Path(directory)
    required = ['base.py', 'network.py', 'description.md']
    required += [f'conf/Model_{k}.json' for k in range(3)]
    required += [f'model/Model_{k}.pth' for k in range(3)]
    missing = [name for name in required if not (directory/name).is_file()]
    if missing:
        raise FileNotFoundError('Submission incomplete; missing: ' + ', '.join(missing))
    for k in range(3):
        path = directory/f'model/Model_{k}.pth'
        with path.open('rb') as stream:
            if stream.read(80).startswith(b'version https://git-lfs.github.com/spec/v1'):
                raise ValueError(f'LFS pointer is not a downloaded weight: {path.name}')
        config = json.loads((directory/f'conf/Model_{k}.json').read_text(encoding='utf-8'))
        if not isinstance(config.get('model'), str):
            raise ValueError(f'Model_{k}.json has no model class')
    return {name: sha256(directory/name) for name in required}
