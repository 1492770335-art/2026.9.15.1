"""Current, market and portfolio signals for stock-specific long-horizon readouts."""
import numpy as np


def signals(fields, event, projectors):
    # The tail is three 9-field expert blocks and one 24-field opening block.
    changes = fields[..., [-49, -40, -31]]
    opening = fields[..., -24:-16]
    local = np.concatenate((event[..., 1:3], changes, opening[..., [1, 3, 5, 7]]), axis=-1)
    market = local.mean(axis=-2, keepdims=True)
    centered = local - market
    sources = [centered, np.broadcast_to(market, local.shape)]
    sources.extend(matrix @ centered for matrix in projectors)
    return np.concatenate(sources, axis=-1).astype(np.float32)
