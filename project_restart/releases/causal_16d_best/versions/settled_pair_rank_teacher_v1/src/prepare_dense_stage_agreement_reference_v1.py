"""Read the frozen chronological predictions of this stage."""
import numpy as np
import experiment_dense_stage_agreement_refit_v1 as model

OUT = model.ROOT/'dense_stage_agreement_verified_reference_v1'

parent = model.tower.ref

model.onset, model.rel = model.tower.src.onset, model.tower.rel

def read_p(day):
    return parent.read_p(day) if day<6 else np.load(OUT/f'rolling_{day:02d}.npy')
