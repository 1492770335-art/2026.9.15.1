"""Current, market and portfolio signals for stock-specific long-horizon readouts."""
import numpy as np


def signals(fields, event, projectors):
    # Tail layout: six 9-field expert blocks (Book, Pressure, Scale, EventAttn, IntradaySeq, Side)
    # followed by one 24-field opening block (total 78 tail columns).
    # Index 2 of each 9-field block is the Y3 delta vs EventNet.
    changes = fields[..., [-76, -67, -58, -49, -40, -31]]
    opening = fields[..., -24:-16]
    local = np.concatenate((event[..., 1:3], changes, opening[..., [1, 3, 5, 7]]), axis=-1)
    market = local.mean(axis=-2, keepdims=True)
    centered = local - market
    sources = [centered, np.broadcast_to(market, local.shape)]
    sources.extend(matrix @ centered for matrix in projectors)
    return np.concatenate(sources, axis=-1).astype(np.float32)
