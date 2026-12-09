"""Read competition parquet days into process memory without feature caches."""
from __future__ import annotations

from pathlib import Path
import numpy as np


class RawMemoryDataset:
    """Lazy, read-only day store backed strictly by the raw competition parquet."""

    def __init__(self, parquet: Path):
        self.parquet = Path(parquet).resolve()
        self._days: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._feature_cols: list[str] | None = None

    def load_day(self, day: int) -> tuple[np.ndarray, np.ndarray]:
        if day not in self._days:
            import polars as pl
            scan = pl.scan_parquet(str(self.parquet))
            if self._feature_cols is None:
                schema_names = scan.collect_schema().names()
                self._feature_cols = sorted(
                    [c for c in schema_names if c.startswith("f")],
                    key=lambda name: int(name[1:]),
                )
                if len(self._feature_cols) != 100:
                    raise ValueError(f"Expected 100 feature columns, found {len(self._feature_cols)}")
            frame = (
                scan.filter(pl.col("date") == day)
                .sort(["time", "code"])
                .collect()
            )
            if frame.is_empty():
                raise ValueError(f"date={day} not found in {self.parquet}")
            x = frame.select(self._feature_cols).to_numpy().astype(np.float16)
            y = frame.select(["y0", "y1", "y2"]).to_numpy().astype(np.float32)
            self._days[day] = (x.reshape(-1, 50, 100), y.reshape(-1, 50, 3))
        return self._days[day]

    def grid(self, day: int) -> np.ndarray:
        return self.load_day(day)[0]

    def labels(self, day: int) -> np.ndarray:
        return self.load_day(day)[1]

    def clear(self) -> None:
        self._days.clear()
