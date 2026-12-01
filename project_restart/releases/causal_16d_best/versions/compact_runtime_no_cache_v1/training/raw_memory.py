"""Read competition parquet days into process memory without feature caches."""
from __future__ import annotations

from pathlib import Path

import numpy as np


class RawMemoryDataset:
    """Lazy, read-only day store backed by the original parquet file."""

    def __init__(self, parquet: Path):
        self.parquet = Path(parquet).resolve()
        self._days: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def load_day(self, day: int) -> tuple[np.ndarray, np.ndarray]:
        if day not in self._days:
            import polars as pl
            frame = (pl.scan_parquet(str(self.parquet))
                     .filter(pl.col("date") == day)
                     .sort(["time", "code"])
                     .collect())
            x = frame.select([f"f{i:03d}" for i in range(100)]).to_numpy().astype(np.float16)
            y = frame.select(["y0", "y1", "y2"]).to_numpy().astype(np.float32)
            value = (x.reshape(-1, 50, 100), y.reshape(-1, 50, 3))
            self._days[day] = value
        return self._days[day]

    def grid(self, day: int) -> np.ndarray:
        return self.load_day(day)[0]

    def labels(self, day: int) -> np.ndarray:
        return self.load_day(day)[1]

    def clear(self) -> None:
        self._days.clear()
