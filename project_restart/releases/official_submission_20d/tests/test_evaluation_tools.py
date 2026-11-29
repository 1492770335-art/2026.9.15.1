"""Tests of release tooling only; not evidence that the missing best model passes."""
import json
import os
from pathlib import Path
import sys
import tempfile
import subprocess
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from common import score_statistics, sufficient_statistics, validate_commit
from official_evaluate import Observer
from common import sha256
from package_submission import package


class EvaluationTools(unittest.TestCase):
    def test_package_refuses_incomplete_model(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(FileNotFoundError):
                package(temp)

    def test_original_evaluator_end_to_end_on_synthetic_fixture(self):
        # A tiny artificial fixture checks tooling, and is never reported as a competition score.
        import polars as pl
        release = Path(__file__).resolve().parents[1]
        official = release/'src/official_original/evaluate.py'
        repo = release.parents[2]
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            commit = root/'commit'
            commit.mkdir()
            (commit/'base.py').write_bytes((repo/'project_restart/original/project/commit_v0/base.py').read_bytes())
            (commit/'network.py').write_text('from .base import BaseModel\nfrom torch import nn\n'
                'class Fixture(BaseModel):\n'
                ' def __init__(self, config):\n  super().__init__(config)\n  self.head=nn.Linear(100,1,bias=False)\n'
                ' def reset(self):\n  pass\n'
                ' def predict(self,x):\n  return self.head(x)\n')
            (commit/'description.md').write_text('Synthetic tooling test only; not a competition model.')
            (commit/'conf').mkdir()
            (commit/'model').mkdir()
            for k in range(3):
                (commit/f'conf/Model_{k}.json').write_text(json.dumps({'model': 'Fixture'}))
                weight = torch.zeros(1, 100)
                weight[0, k] = 1
                torch.save({'head.weight': weight}, commit/f'model/Model_{k}.pth')
            rng = np.random.default_rng(7)
            x = rng.normal(size=(500, 100)).astype(np.float32)
            values = {f'f{k}': x[:, k] for k in range(100)}
            values.update(date=np.repeat([0, 1], 250), time=np.tile(np.repeat(np.arange(5), 50), 2),
                          code=np.tile(np.arange(50), 10))
            values.update({f'y{k}': x[:, k]+rng.normal(size=500)*.1 for k in range(3)})
            pl.DataFrame(values).write_parquet(root/'data.parquet')
            command = [sys.executable, str(release/'src/official_evaluate.py'), '--official', str(official),
                '--expected-evaluator-sha256', sha256(official), '--commit', str(commit),
                '--data', str(root/'data.parquet'), '--output', str(root/'results'),
                '--prediction-dir', str(root/'predictions'), '--device', 'cpu',
                '--dates', '0', '1', '--train-dates', '0']
            env = dict(os.environ, PYTHONPATH='', PYTHONIOENCODING='utf-8')
            subprocess.run(command, cwd=temp, env=env, check=True, capture_output=True, text=True, timeout=60)
            score = json.loads((root/'results/score.json').read_text())
            self.assertEqual(score['rows'], 500)
            self.assertEqual(score['scope'], 'mixed_train_and_validation')
            self.assertEqual(len(list((root/'predictions').glob('prediction_sequence_*.npy'))), 2)
            self.assertEqual(len((root/'results/daily_scores.csv').read_text().splitlines()), 3)
            self.assertEqual(score['official']['score'], score['score_official_4dp'])

    def test_pooled_score_is_not_daily_average(self):
        rng = np.random.default_rng(81)
        p, y = rng.normal(size=(400, 3)), rng.normal(size=(400, 3))
        p[100:] += 2
        y[100:] += 3
        sums = sufficient_statistics(p[:100], y[:100])+sufficient_statistics(p[100:], y[100:])
        result = score_statistics(sums)
        corr = [np.corrcoef(p[:, k], y[:, k])[0, 1] for k in range(3)]
        np.testing.assert_allclose([result[f'Y{k+1}'] for k in range(3)], corr, atol=1e-14)
        self.assertAlmostEqual(result['score_unrounded'], np.dot(corr, [.2, .3, .5]), places=14)
        self.assertEqual(result['rows'], 400)

    def test_nonfinite_rejected(self):
        with self.assertRaises(ValueError):
            sufficient_statistics(np.full((50, 3), np.nan), np.ones((50, 3)))

    def test_missing_package_and_lfs_pointer_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            with self.assertRaises(FileNotFoundError):
                validate_commit(root)
            for name in ['base.py', 'network.py', 'description.md']:
                (root/name).write_text('')
            for k in range(3):
                for name, content in [(f'conf/Model_{k}.json', json.dumps({'model': 'Example'})),
                                      (f'model/Model_{k}.pth', 'version https://git-lfs.github.com/spec/v1\n')]:
                    path = root/name
                    path.parent.mkdir(exist_ok=True)
                    path.write_text(content)
            with self.assertRaises(ValueError):
                validate_commit(root)

    def test_observer_preserves_outputs_and_resets(self):
        class Dummy:
            def __init__(self, label):
                self.label, self.ticks = label, 0
            def reset(self):
                self.ticks = 0
            def predict(self, x):
                self.ticks += 1
                return x[:, :1]+self.label+self.ticks
        with tempfile.TemporaryDirectory() as temp:
            models = [Dummy(k) for k in range(3)]
            observer = Observer(temp, 'cpu')
            observer.attach(models)
            for _ in range(2):
                for model in models:
                    model.reset()
                for tick in range(4):
                    for label, model in enumerate(models):
                        output = model.predict(torch.zeros(50, 100))
                        self.assertTrue(torch.equal(output, torch.full((50, 1), float(label+tick+1))))
            observer.flush()
            self.assertEqual(observer.reset_counts, [2, 2, 2])
            self.assertEqual(len(observer.latencies), 8)
            self.assertEqual(len(observer.files), 2)
            np.testing.assert_array_equal(np.load(observer.files[0]), np.load(observer.files[1]))


if __name__ == '__main__':
    unittest.main()
