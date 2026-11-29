"""Read-only source/data/provenance preflight; does not claim dynamic causality proof."""
import argparse
import ast
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import tarfile

import numpy as np
import polars as pl

from common import sha256, write_json


def git(root, *args):
    return subprocess.check_output(['git', '-C', str(root), *args]).decode('utf-8').strip()


def scan_sources(root, release):
    files = sorted(release.rglob('*.py'))
    paths = [release/'versions/settled_pair_rank_teacher_v1/src',
             release/'versions/replica_innovation_labels_v1/src',
             release/'versions/basket_cash_feedback_v1/src', release/'src']
    modules = {}
    for directory in paths:
        for path in sorted(directory.glob('*.py')):
            modules.setdefault(path.stem, path)
    dependencies, inventory, findings = {}, [], []
    io_names = {'load', 'read_bytes', 'read_text', 'load_state_dict', 'Booster', 'read_parquet', 'scan_parquet'}
    for path in files:
        text = path.read_text(encoding='utf-8-sig')
        tree = ast.parse(text, filename=str(path))
        imports = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.update(a.name.split('.')[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.add(node.module.split('.')[0])
            elif isinstance(node, ast.Call):
                name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, 'id', '')
                if name in io_names:
                    findings.append({'path': path.relative_to(root).as_posix(), 'line': node.lineno,
                                     'kind': 'io_review_required', 'expression': ast.get_source_segment(text, node)})
        if modules.get(path.stem) == path:
            dependencies[path.stem] = sorted(imports & modules.keys())
        inventory.append({'path': path.relative_to(root).as_posix(), 'sha256': sha256(path),
                          'lines': len(text.splitlines())})
    pending = ['experiment_dense_settled_pair_rank_teacher_v1']
    reached = set()
    while pending:
        name = pending.pop()
        if name not in reached:
            reached.add(name)
            pending.extend(dependencies.get(name, []))
    # AST coverage is an inventory, not a proof that all imports are runtime dependencies.
    return {'python_files_parsed': len(files), 'source_inventory': inventory,
            'static_import_closure': sorted(reached), 'closure_count': len(reached),
            'closure_note': 'Includes training imports; dynamic imports may add dependencies.',
            'io_review_inventory': findings}


def audit_data(path):
    scan = pl.scan_parquet(path)
    columns = scan.collect_schema().names()
    features = sorted([c for c in columns if re.fullmatch(r'f\d+', c)], key=lambda c: int(c[1:]))
    if len(features) != 100 or [int(c[1:]) for c in features] != list(range(100)):
        raise ValueError('Expected f0..f99, allowing zero padding but no duplicate indices')
    rows = []
    dates = scan.select(pl.col('date').unique().sort()).collect()['date'].to_list()
    for day in dates:
        frame = scan.filter(pl.col('date') == day).sort('time', 'code').collect()
        n = frame.height
        if n % 50:
            raise ValueError(f'Incomplete tick on date {day}')
        code = frame['code'].to_numpy().reshape(-1, 50)
        time = frame['time'].to_numpy().reshape(-1, 50)
        if not (code == np.arange(50)).all() or not (time == np.arange(len(time))[:, None]).all():
            raise ValueError(f'Unexpected grid on date {day}')
        x = frame.select(features).to_numpy().astype(np.float32)
        y = frame.select('y0', 'y1', 'y2').to_numpy()
        if not np.isfinite(x).all() or not np.isfinite(y).all():
            raise ValueError(f'Nonfinite public data on date {day}')
        rows.append({'date': int(day), 'day_number': int(day)+1, 'rows': n, 'ticks': n//50,
                     'feature_nonfinite_count': 0, 'label_nonfinite_count': 0,
                     'codes_0_to_49': True, 'time_equals_tick_counter': True})
    if dates != list(range(20)) or sum(r['rows'] for r in rows) != 4681350:
        raise ValueError('Not the complete official 20-day public dataset')
    return {'status': 'PASS', 'sha256': sha256(path), 'bytes': path.stat().st_size,
            'rows': sum(r['rows'] for r in rows), 'ticks': sum(r['ticks'] for r in rows),
            'days': rows, 'feature_columns_in_order': features}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--archive', type=Path, required=True)
    args = p.parse_args()
    root = args.repo.resolve()
    out = root/'project_restart/releases/official_submission_20d'
    upstream = root/'project_restart/releases/causal_16d_best'
    result = scan_sources(root, upstream)
    result['checked_at'] = datetime.now(timezone(timedelta(hours=8))).isoformat()
    result['base_commit'] = git(root, 'rev-parse', 'origin/release/causal-16d-best')
    result['protected_refs'] = {'main': git(root, 'rev-parse', 'origin/main'),
                              'release/causal-16d-best': result['base_commit']}
    tracked = git(root, 'ls-files').splitlines()
    result['best_release_tracked_parameter_files'] = [name for name in tracked
        if name.startswith('project_restart/releases/causal_16d_best/') and
        Path(name).suffix in {'.pth', '.pt', '.npz', '.npy', '.pkl', '.safetensors'}]
    result['historical_parameter_paths'] = [line for line in git(root, 'rev-list', '--objects', '--all').splitlines()
        if ' ' in line and line.split(' ', 1)[1].startswith(('local_runs/', 'project_restart/releases/causal_16d_best/'))
        and Path(line.split(' ', 1)[1]).suffix in {'.pth', '.pt', '.npz', '.npy', '.pkl', '.safetensors'}]
    result['lfs_files'] = git(root, 'lfs', 'ls-files', '--size').splitlines()
    result['data'] = audit_data(args.data.resolve())
    pointer = git(root, 'show', 'origin/release/causal-16d-best:project_restart/original/project/data/public.parquet')
    expected = re.search(r'oid sha256:([0-9a-f]{64})', pointer).group(1)
    if expected != result['data']['sha256']:
        raise ValueError('Local public data differs from GitHub LFS OID')
    result['data']['matches_remote_lfs_oid'] = True
    original = root/'project_restart/original/project/script/evaluate.py'
    archive_matches = []
    archived_evaluator = None
    with tarfile.open(args.archive, 'r:gz') as archive:
        import hashlib
        for member in archive.getmembers():
            if member.isfile() and member.name.endswith('/script/evaluate.py'):
                archived_evaluator = archive.extractfile(member).read()
                archive_matches.append({'member': member.name,
                    'sha256': hashlib.sha256(archived_evaluator).hexdigest()})
    if len(archive_matches) != 1:
        raise ValueError('Expected one original evaluator in archive')
    # Windows Git may check text out with CRLF. Preserve original archive bytes for evaluation.
    same_text = original.read_bytes().replace(b'\r\n', b'\n') == archived_evaluator.replace(b'\r\n', b'\n')
    if not same_text:
        raise ValueError('Repository evaluator differs from original beyond line endings')
    verbatim = out/'src/official_original/evaluate.py'
    verbatim.parent.mkdir(parents=True, exist_ok=True)
    verbatim.write_bytes(archived_evaluator)
    result['official_evaluator'] = {'path': verbatim.relative_to(root).as_posix(),
        'sha256': sha256(verbatim), 'archive_members': archive_matches,
        'repository_checkout_sha256': sha256(original),
        'repository_matches_after_line_ending_normalization': same_text,
        'matches_original_archive': sha256(verbatim) == archive_matches[0]['sha256']}
    result['original_archive'] = {'sha256': sha256(args.archive), 'bytes': args.archive.stat().st_size}
    result['status'] = 'BLOCKED_MISSING_TRAINED_ARTIFACTS'
    write_json(out/'results/repository_preflight.json', result)
    write_json(out/'results/data_audit.json', result['data'])
    print(json.dumps({k: result[k] for k in ('status', 'base_commit', 'python_files_parsed', 'closure_count',
          'best_release_tracked_parameter_files', 'historical_parameter_paths', 'official_evaluator')}, indent=2))


if __name__ == '__main__':
    main()
