"""Create commit.zip only after a complete, actually measured release is ready."""
import argparse
import json
from pathlib import Path
import zipfile

from common import sha256, validate_commit, write_json


def package(root):
    root = Path(root)
    hashes = validate_commit(root/'commit')
    score = json.loads((root/'results/final_score.json').read_text(encoding='utf-8'))
    audit = json.loads((root/'results/model_correctness.json').read_text(encoding='utf-8'))
    if score.get('status') != 'MEASURED' or score.get('rows') != 4681350:
        raise ValueError('No actual complete 20-day final-model score')
    if score.get('train_dates') != list(range(20)) or score.get('evaluation_dates') != list(range(20)):
        raise ValueError('Final score must explicitly identify 20-day training and evaluation dates')
    if score.get('scope') != 'in_sample':
        raise ValueError('Final 20-day public training score must be labeled in_sample')
    if score.get('submission_file_sha256') != hashes:
        raise ValueError('Measured submission files differ from package files')
    if audit.get('status') != 'PASS' or audit.get('submission_file_sha256') != hashes:
        raise ValueError('No passing correctness report for these exact submission files')
    if (audit.get('external_data_policy') != 'PROHIBITED' or audit.get('external_data_used') is not False
            or audit.get('provenance_checks') != 'PASS'):
        raise ValueError('Domestic-only parameter provenance has not passed')
    paths = sorted(p for p in (root/'commit').rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    expected = {'base.py', 'network.py', 'description.md'}
    expected |= {f'conf/Model_{k}.json' for k in range(3)}
    expected |= {f'model/Model_{k}.pth' for k in range(3)}
    actual = {p.relative_to(root/'commit').as_posix() for p in paths}
    if actual != expected:
        raise ValueError('Extra submission files require an explicit organizer-approved packaging change')
    target = root/'commit.zip'
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED) as archive:
        for path in paths:
            archive.write(path, path.relative_to(root).as_posix())
    with zipfile.ZipFile(target) as archive:
        if archive.testzip() is not None or set(archive.namelist()) != {'commit/'+n for n in expected}:
            raise ValueError('ZIP verification failed')
    write_json(root/'results/package_hashes.json', {'zip_sha256': sha256(target), 'files': hashes})
    return target


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--release', type=Path, required=True)
    print(package(cli.parse_args().release))
