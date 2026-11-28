"""Recreate the four full validation dates and their independently processed prefixes."""
import json
from pathlib import Path

import numpy as np
from runtime import BASE,BASE_SCORE,LAYERS,checked,configure,range_parser,run_range


def score(args):
    configure(args)
    from version_paths import CACHE
    from experiment_causal_cross_horizon_ridge_v1 import measure
    art = args.run_dir.resolve()/'artifacts'
    rows,daily = [],[]
    for d in range(16,20):
        name = f'full_{d}.npy'
        old = checked(art/BASE,name)
        q = checked(art/LAYERS[-1][1],name)
        short = checked(art/LAYERS[-1][1],f'prefix_{d}.npy')
        err = float(np.abs(q[:len(short)]-short).max())
        y = np.load(CACHE/f'day_{d:02d}_y.npy')
        rows.append(tuple(v.reshape(-1,3) for v in (old,q,y)))
        daily.append(dict(day=d+1,prefix_error=err,**measure(rows[-1:])))
    pooled = measure(rows)
    if pooled['rows']!=936250 or abs(pooled['baseline_score']-BASE_SCORE)>2e-8:
        raise ValueError(f'Incorrect validation split or upstream model: {pooled}')
    args.report.write_text(json.dumps(dict(pooled=pooled,daily=daily),indent=2))
    print(pooled,flush=True)


if __name__=='__main__':
    cli = range_parser(__doc__)
    cli.add_argument('--report',type=Path,default=Path('settled_pair_replay.json'))
    args = cli.parse_args()
    run_range(args,'replay')
    if args.stage is None and args.stop==len(LAYERS):
        score(args)
