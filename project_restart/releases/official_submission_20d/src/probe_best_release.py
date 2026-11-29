"""Import the upstream release in a fresh process and record the first real blocker.

No training is started; no substitute weights or cached test predictions are made.
"""
import argparse
from pathlib import Path
import sys
import traceback
from types import SimpleNamespace

from common import write_json


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--repo', type=Path, required=True)
    cli.add_argument('--run-dir', type=Path, required=True)
    args = cli.parse_args()
    release = args.repo.resolve()/'project_restart/releases/causal_16d_best'
    source = release/'versions/settled_pair_rank_teacher_v1'
    sys.path.insert(0, str(source))
    result = {'status': 'NOT_RUN', 'trained_weights_loaded': False, 'model_evaluated': False}
    try:
        import runtime
        runtime.configure(SimpleNamespace(run_dir=args.run_dir.resolve(), prior_src=release/'src', rolling=None))
        import importlib
        module = importlib.import_module('experiment_dense_settled_pair_rank_teacher_v1')
        weight = module.OUT/'weights.npz'
        result['expected_final_coefficients_relative_to_run_dir'] = str(weight.relative_to(args.run_dir.resolve()))
        if not weight.is_file():
            raise FileNotFoundError('Missing best release fitted coefficients: '+str(weight))
        import numpy as np
        with np.load(weight) as state:
            result['coefficient_keys'] = list(state.keys())
        result['status'] = 'COEFFICIENTS_PRESENT_MODEL_NOT_YET_VERIFIED'
    except Exception as error:
        result.update(status='BLOCKED', error_type=type(error).__name__, error=str(error), traceback=traceback.format_exc())
    write_json(args.repo.resolve()/'project_restart/releases/official_submission_20d/results/import_probe.json', result)
    print(result['status'], result.get('error', ''))
    return 0 if result['status'].startswith('COEFFICIENTS_PRESENT') else 2


if __name__ == '__main__':
    raise SystemExit(main())
