"""Small runtime context shared by the reproducible expert trainers."""
from __future__ import annotations

import os
from pathlib import Path


class RuntimePrior:
    def __init__(self) -> None:
        root = Path(os.environ.get("TULIN_RUN_DIR", Path(__file__).resolve().parent))
        self.ART = root / ".training_artifacts"
        self.grid = None
        self.labels = None


prior = RuntimePrior()
