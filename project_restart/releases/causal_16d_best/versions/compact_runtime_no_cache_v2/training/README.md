# Training package

This directory contains the cache-free training helpers for the compact
submission. The evaluator only uses `../commit`.

`raw_memory.py` reads the original parquet file one trading day at a time and
keeps the arrays in the current process. `train.py` trains the event and book
experts sequentially, replays days 8 through 15 in memory, and calls
`fit_partial_curve.py` to refit the final causal readout. The fitter keeps
only sufficient statistics and writes `model/partial_curve.npz`.
`y3_diagnostic.py` replays the three existing Y3 stage commits and records the
two forward-split diagnostics. None of these scripts writes `day_*`, `side_*`,
`rolling_*`, or fold prediction files.

From the version directory, run:

```bash
./train.sh /path/to/public.parquet ./training_output
```

Set `PYTHON_BIN=/path/to/python` when the environment is not the shell
default. The selected environment must provide the packages in
`../requirements.txt`.

The minimal source closure is included in `source/`. It can be overridden with
`TRAINING_SOURCE=/path/to/src`. GPU training requires the versions in
`../requirements.txt`.
