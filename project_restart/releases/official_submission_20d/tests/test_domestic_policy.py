"""Policy unit tests; not a substitute for complete model provenance review."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from domestic_only_policy import audit_hook, forbidden_path, reject_external, zero_correction


class DomesticPolicy(unittest.TestCase):
    def test_external_artifact_and_network_rejected(self):
        for name in ['artifacts/fi2010_transfer_v1/external.pth', 'fi2010.zip',
                     r'C:\run\artifacts\external_event_prior_v1\model.npz',
                     '/run/y3_external_panel_message_origins_v1/model.npz']:
            with self.assertRaises(RuntimeError):
                audit_hook('open', (name, 'rb', 0))
        with self.assertRaises(RuntimeError):
            audit_hook('socket.connect', (None, ('example.org', 443)))
        with self.assertRaises(RuntimeError):
            reject_external()

    def test_domestic_sources_and_arrays_remain_usable(self):
        self.assertFalse(forbidden_path('/src/experiment_external_event_prior_v1.py'))
        self.assertFalse(forbidden_path('/src/artifacts/joint_transformer/cache/day_00_x.npy'))
        value = zero_correction(np.ones((17, 50, 100)), np.ones((17, 50, 3)))
        self.assertEqual(value.shape, (17, 50))
        self.assertEqual(value.dtype, np.float32)
        self.assertEqual(float(value.sum()), 0)


if __name__ == '__main__':
    unittest.main()
