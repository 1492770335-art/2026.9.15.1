from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'src'))
from lazy_market import LazyMarketArray


class LazyMarket(unittest.TestCase):
    def test_exact_original_float32_market_features(self):
        raw = np.random.default_rng(4).normal(size=(1100*50, 100)).astype(np.float16)
        lazy = LazyMarketArray(raw)
        x = raw.astype(np.float32)
        grid = x.reshape(-1, 50, 100)
        full = np.concatenate((x, np.repeat(grid.mean(1), 50, axis=0),
                               np.repeat(grid.std(1, ddof=1), 50, axis=0)), axis=1)
        ids = np.array([[0, 49, 50, 1023*50], [900, 1024*50, 1024*50+49, len(raw)-1]])
        np.testing.assert_array_equal(lazy[ids], full[ids])
        self.assertIs(lazy.raw, raw)


if __name__ == '__main__':
    unittest.main()
