"""Read the frozen chronological predictions of this stage."""
import numpy as np
import experiment_dense_quote_margin_graph_v1 as model

parent=model.ref

OUT=model.OUT.parent/'dense_quote_margin_graph_verified_reference_v1'

def read_p(day):
    return parent.read_p(day) if day<6 else np.load(OUT/f'rolling_{day:02d}.npy')
