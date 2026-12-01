This directory is the minimal source closure for training/train.py.
This directory contains only the source closure used by `training.train`.
It has no cache generator, fold prediction writer, or legacy experiment entry
point. Raw days and labels are supplied by `training.raw_memory` at runtime.
