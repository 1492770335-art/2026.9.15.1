"""Materialize the earlier releases' intermediate forecasts from their fitted local weights."""
import hashlib
import importlib
import json
import runpy

import numpy as np
from runtime import BASE,BASE_COMMIT,BASE_SCORE,VERSIONS,arguments,checked,configure,manifest,save


def history(directory):
    hashes = {}
    for day in range(6,16):
        name = f'rolling_{day:02d}.npy'
        path = directory/name
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}. Complete the upstream release training first.')
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def prepare(args):
    configure(args,upstream_only=True)
    from version_paths import CACHE
    from prepare_dense_settled_reference_v1 import update
    from experiment_causal_cross_horizon_ridge_v1 import measure
    import experiment_bid_ask_side_network_v1 as side
    art = args.run_dir.resolve()/'artifacts'
    groups = [(m,d) for m,_,d in runpy.run_path(str(VERSIONS/'basket_cash_feedback_v1/stages.py'))['STAGES']]
    replica = [(m,d) for m,_,d,_ in runpy.run_path(str(VERSIONS/'replica_innovation_labels_v1/layers.py'))['LAYERS']]
    basket_names = {name for _,name in groups}
    basket_commit = '5006dc8ee454ed84304a92c034a51c5575488fd4'
    groups.extend(replica)
    models = []
    aliases = {groups[-len(replica)-1][1]:'dense_basket_release_verified_reference_v1',groups[-1][1]:BASE}
    for module,stream in groups:
        mod = importlib.import_module(module)
        with np.load(mod.OUT/'weights.npz') as f:
            models.append((mod,dict(f),stream))
        manifest(art/stream,history(art/stream),commit=basket_commit if stream in basket_names else BASE_COMMIT)
        if stream in aliases:
            directory = art/aliases[stream]
            directory.mkdir(exist_ok=True)
            for d in range(6,16):
                name = f'rolling_{d:02d}.npy'
                save(directory,name,np.load(art/stream/name))
            manifest(directory,history(directory),commit=basket_commit if stream in basket_names else BASE_COMMIT)
    rows = []
    for d in range(16,20):
        raw,grid = [np.load(CACHE/f'day_{d:02d}_{k}.npy',mmap_mode='r') for k in ('x','time')]
        for kind in ('full','prefix'):
            name = f'{kind}_{d}.npy'
            p = checked(art/'dense_five_tick_verified_reference_v1',name)
            for mod,params,stream in models:
                inputs = raw[:len(p)],grid[:len(p)].astype(int),p
                p = (mod.predict(*inputs,params) if hasattr(mod,'predict')
                     else update(mod,*inputs,params['code'],params['bank'],params['w']))
                commit = basket_commit if stream in basket_names else BASE_COMMIT
                manifest(art/stream,{name:save(art/stream,name,p)},commit=commit)
                if stream in aliases:
                    dest = art/aliases[stream]
                    manifest(dest,{name:save(dest,name,p)},commit=commit)
            if kind=='full':
                full = p
            elif not np.abs(p-full[:len(p)]).max()<1e-4:
                raise ValueError(f'Previous release prefix mismatch on day {d+1}')
        y = np.load(CACHE/f'day_{d:02d}_y.npy')
        rows.append(tuple(z.reshape(-1,3) for z in (full,full,y)))
        print(f'Prepared previous release and intermediate forecasts for day {d+1}',flush=True)
    score = measure(rows)
    if abs(score['score']-BASE_SCORE)>2e-8 or score['rows']!=936250:
        raise ValueError(f'Unexpected previous release score: {score}')
    # These earlier bid/ask specialists supply the distribution seen by the peer graph.
    side.OUT.mkdir(parents=True,exist_ok=True)
    for end in (4,6,8,12,16):
        if not (side.OUT/f'net_{end}.pth').is_file():
            side.train(end)
    print('Upstream',json.dumps(score),flush=True)


if __name__=='__main__':
    prepare(arguments(__doc__).parse_args())
