"""Exact float32 market features, retaining float16 source storage to reduce RAM."""
import numpy as np


class LazyMarketArray:
    def __init__(self, raw):
        if raw.ndim != 2 or raw.shape[1] != 100 or len(raw) % 50:
            raise ValueError('Expected complete sorted 50-stock ticks')
        self.raw = raw
        self.shape = (len(raw), 300)
        ticks = len(raw)//50
        self.mean = np.empty((ticks, 100), dtype=np.float32)
        self.std = np.empty_like(self.mean)
        for begin in range(0, ticks, 1024):
            end = min(begin+1024, ticks)
            grid = raw[begin*50:end*50].astype(np.float32).reshape(-1, 50, 100)
            self.mean[begin:end] = grid.mean(1)
            self.std[begin:end] = grid.std(1, ddof=1)

    def __len__(self):
        return len(self.raw)

    def __getitem__(self, index):
        return np.concatenate((self.raw[index].astype(np.float32), self.mean[index//50], self.std[index//50]), axis=-1)
