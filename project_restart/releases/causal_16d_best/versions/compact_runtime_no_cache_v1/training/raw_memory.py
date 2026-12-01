"""Read competition parquet days into process memory without feature caches."""
from __future__ import annotations

from io import BytesIO
from pathlib import Path
import subprocess
import sys

import numpy as np


_READER = r'''
import sys
import numpy as np
import pandas as pd

path, day = sys.argv[1], int(sys.argv[2])
frame = pd.read_parquet(path)
frame = frame.loc[frame["date"] == day].sort_values(["time", "code"])
x = frame[[f"f{i:03d}" for i in range(100)]].to_numpy(dtype=np.float16)
y = frame[["y0", "y1", "y2"]].to_numpy(dtype=np.float32)
np.savez(sys.stdout.buffer, x=x.reshape(-1, 50, 100), y=y.reshape(-1, 50, 3))
'''


class RawMemoryDataset:
    """Lazy, read-only day store backed by the original parquet file."""

    def __init__(self, parquet: Path, reader_python: str | None = None):
        self.parquet = Path(parquet).resolve()
        self.reader_python = reader_python or "/home/xzr/miniconda3/bin/python"
        self._days: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def load_day(self, day: int) -> tuple[np.ndarray, np.ndarray]:
        if day not in self._days:
            try:
                import pandas as pd
                frame = pd.read_parquet(self.parquet)
                frame = frame.loc[frame["date"] == day].sort_values(["time", "code"])
                x = frame[[f"f{i:03d}" for i in range(100)]].to_numpy(dtype=np.float16)
                y = frame[["y0", "y1", "y2"]].to_numpy(dtype=np.float32)
                value = (x.reshape(-1, 50, 100), y.reshape(-1, 50, 3))
            except (ImportError, ModuleNotFoundError):
                proc = subprocess.run(
                    [self.reader_python, "-c", _READER, str(self.parquet), str(day)],
                    check=True,
                    stdout=subprocess.PIPE,
                )
                with np.load(BytesIO(proc.stdout)) as stored:
                    value = (stored["x"], stored["y"])
            self._days[day] = value
        return self._days[day]

    def grid(self, day: int) -> np.ndarray:
        return self.load_day(day)[0]

    def labels(self, day: int) -> np.ndarray:
        return self.load_day(day)[1]

    def clear(self) -> None:
        self._days.clear()


def verify_against_cache(dataset: RawMemoryDataset, cache: Path, days=range(20)) -> None:
    """Check the raw reader before a long training run."""
    for day in days:
        x, y = dataset.load_day(day)
        old_x = np.load(cache / f"day_{day:02d}_x.npy", mmap_mode="r")
        old_y = np.load(cache / f"day_{day:02d}_y.npy", mmap_mode="r")
        np.testing.assert_array_equal(x, old_x)
        np.testing.assert_array_equal(y, old_y)
