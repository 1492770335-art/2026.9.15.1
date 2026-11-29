"""Resuming preserves model, optimizer, RNG and losses across completed epochs."""
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from resume_k16 import install


class ResumeK16(unittest.TestCase):
    def test_interruption_matches_uninterrupted_updates(self):
        def setup(directory):
            source = SimpleNamespace(OUT=directory)
            def original_install(source):
                context = {'model': 'fixture_s42_y0', 'epoch': 0}
                def epoch(model, X, Y, tid, order, opt, device):
                    context['epoch'] += 1
                    loss = (model(torch.rand(8, 2))-Y).square().mean()
                    opt.zero_grad(); loss.backward(); opt.step()
                    return float(loss.detach())
                source.train_epoch_fn = epoch
                return context
            reproduction = SimpleNamespace(install_progress_logging=original_install)
            install(reproduction)
            reproduction.install_progress_logging(source)
            return source
        def train(source, model, optimizer):
            return source.train_epoch_fn(model, [0]*8, torch.ones(8, 1), None, None, optimizer, 'cpu')
        with tempfile.TemporaryDirectory() as first, tempfile.TemporaryDirectory() as second:
            with patch('torch.cuda.get_rng_state_all', return_value=[]), patch('torch.cuda.set_rng_state_all'):
                torch.manual_seed(42)
                a = torch.nn.Linear(2, 1); oa = torch.optim.AdamW(a.parameters(), lr=.02)
                sa = setup(first)
                expected_losses = [train(sa, a, oa), train(sa, a, oa)]
                torch.manual_seed(42)
                b = torch.nn.Linear(2, 1); ob = torch.optim.AdamW(b.parameters(), lr=.02)
                sb = setup(second)
                train(sb, b, ob)
                # Fresh process/model with arbitrary RNG state; restore skipped epoch from checkpoint.
                torch.manual_seed(999)
                c = torch.nn.Linear(2, 1); oc = torch.optim.AdamW(c.parameters(), lr=.02)
                sc = setup(second)
                actual_losses = [train(sc, c, oc), train(sc, c, oc)]
                self.assertEqual(expected_losses, actual_losses)
                for name, value in a.state_dict().items():
                    self.assertTrue(torch.equal(value, c.state_dict()[name]))


if __name__ == '__main__':
    unittest.main()
