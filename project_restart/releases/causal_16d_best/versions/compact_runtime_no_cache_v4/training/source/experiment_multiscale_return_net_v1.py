"""Shared raw-data context and target scales for the compact experts."""
from __future__ import annotations

import numpy as np

from runtime_context import prior

OUT = prior.ART / "multiscale_return_net_v1"
SCALE = np.array([.559, .272, .161], dtype=np.float32)


def grid(day):
    if prior.grid is None:
        raise RuntimeError("raw dataset is not attached")
    return prior.grid(day)
