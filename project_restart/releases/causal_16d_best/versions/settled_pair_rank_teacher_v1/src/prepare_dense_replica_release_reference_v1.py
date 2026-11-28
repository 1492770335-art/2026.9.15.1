"""Read the frozen chronological predictions of this stage."""
from pathlib import Path
import numpy as np
from prepare_dense_basket_release_reference_v1 import short_market_changes

from version_paths import ROOT as RUN_ROOT
ROOT = RUN_ROOT

ARCHIVE = ROOT / 'artifacts/dense_replica_innovation_labels_v1'

SOURCE = ROOT / 'artifacts/dense_replica_innovation_verified_reference_v1'

OUT = ROOT / 'artifacts/dense_replica_release_verified_reference_v1'

def read_p(day):
    if day < 6:
        from prepare_dense_replica_innovation_reference_v1 import read_p as early
        return early(day)
    return np.load(OUT / f'rolling_{day:02d}.npy')

def read_with_short_market(day):
    p = read_p(day)
    if 8 <= day < 16:
        p[..., 0] += short_market_changes()[day][:, None]
    return p
