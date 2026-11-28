"""Read the frozen chronological predictions of this stage."""
import numpy as np
import experiment_dense_stage_revision_dynamics_v1 as model

parent = model.ref

OUT = model.ROOT/'dense_stage_revision_dynamics_verified_reference_v1'

def read_p(day):
    return parent.read_p(day) if day<6 else np.load(OUT/f'rolling_{day:02d}.npy')
