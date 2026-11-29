"""Snapshot real progress and hash release files before a Git commit."""
import hashlib
import io
import json
from pathlib import Path
import unittest

from common import sha256, write_json


def main():
    release = Path(__file__).resolve().parents[1]
    repo = release.parents[2]
    run = repo/'local_runs/source_rebuild'
    suite = unittest.defaultTestLoader.discover(str(release/'tests'))
    buffer = io.StringIO()
    result = unittest.TextTestRunner(stream=buffer, verbosity=2).run(suite)
    write_json(release/'results/tooling_tests.json', {'status': 'PASS' if result.wasSuccessful() else 'FAIL',
        'tests_run': result.testsRun, 'log': buffer.getvalue(), 'best_model_dynamic_tests_passed': False})
    if not result.wasSuccessful():
        raise RuntimeError(buffer.getvalue())
    for stage in ('backbone', 'pressure', 'spread', 'bar', 'factor', 'k16'):
        log = run/f'{stage}_16d.log'
        if log.exists():
            target = release/f'results/source_rebuild/{stage}_16d.log'
            target.write_text(log.read_text(encoding='utf-8').replace(str(repo), '$REPO'), encoding='utf-8', newline='\n')
    manifest_path = release/'manifest.json'
    for path in release.rglob('*'):
        if (path.is_file() and path.suffix in {'.py', '.md', '.json', '.csv', '.log', '.txt'}
                and not any(part in {'.venv', '__pycache__'} for part in path.relative_to(release).parts)
                and path != release/'src/official_original/evaluate.py'):
            if 'intermediate' not in path.relative_to(release).parts:
                path.write_bytes(path.read_bytes().replace(b'\r\n', b'\n'))
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['external_data_policy'] = 'PROHIBITED'
    manifest['historical_model_eligible_for_submission'] = False
    manifest['release_file_sha256'] = {p.relative_to(release).as_posix(): sha256(p)
        for p in sorted(release.rglob('*')) if p.is_file() and p != manifest_path
        and not any(part in {'.venv', '__pycache__'} for part in p.relative_to(release).parts)}
    write_json(manifest_path, manifest)
    print('Recorded', result.testsRun, 'tooling tests and', len(manifest['release_file_sha256']), 'file hashes')


if __name__ == '__main__':
    main()
