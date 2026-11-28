"""Configure the released source stack and manage locally generated forecast streams."""
import argparse
import hashlib
import importlib
from functools import lru_cache
import json
import os
from pathlib import Path
import sys

import numpy as np
from layers import LAYERS

HERE = Path(__file__).resolve().parent
VERSIONS = HERE.parent
BASE_COMMIT = '1ba2f7e2a5de44c7dcd57bc0b0e8d8eda2a054da'
BASE_SCORE = 0.3741884928047098
BASE = 'dense_replica_release_verified_reference_v1'
LEGACY = {'experiment_dense_overlapping_print_covariance_v1',
          'experiment_dense_cross_feature_innovations_v1',
          'experiment_dense_all_vintage_book_value_v1'}


def arguments(description):
    cli = argparse.ArgumentParser(description=description)
    cli.add_argument('--run-dir',type=Path,required=True)
    cli.add_argument('--prior-src',type=Path,required=True)
    cli.add_argument('--rolling',type=Path)
    return cli


def configure(args, *, upstream_only=False):
    sys.setrecursionlimit(max(6000,sys.getrecursionlimit()))
    os.environ['TULIN_RUN_DIR'] = str(args.run_dir.resolve())
    os.environ['TULIN_PRIOR_SRC'] = str(args.prior_src.resolve())
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
    if args.rolling:
        os.environ['TULIN_ROLLING'] = str(args.rolling.resolve())
    paths = ([] if upstream_only else [HERE/'src'])+[VERSIONS/name/'src' for name in
             ('replica_innovation_labels_v1','basket_cash_feedback_v1','five_tick_field_curve_v1')]
    sys.path[:0] = list(map(str,[*paths,args.prior_src.resolve(),VERSIONS.parent/'src']))
    import torch
    torch.set_num_threads(2)
    importlib.import_module('experiment_dense_market_conditional_graph_risk_v1')


def save(directory,name,p):
    directory.mkdir(parents=True,exist_ok=True)
    path = directory/name
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        with temporary.open('wb') as f:
            np.save(f,p)
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        temporary.replace(path)
        return digest
    finally:
        temporary.unlink(missing_ok=True)


def manifest(directory,hashes,commit=BASE_COMMIT):
    path = directory/'verified.json'
    info = json.loads(path.read_text()) if path.exists() else {}
    info.setdefault('hashes',{}).update(hashes)
    info.setdefault('commit',commit)
    temporary = path.with_suffix(f'.{os.getpid()}.tmp')
    try:
        temporary.write_text(json.dumps(info,indent=2))
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def checked(directory,name):
    file = directory/name
    book = json.loads((directory/'verified.json').read_text())
    if hashlib.sha256(file.read_bytes()).hexdigest() != book['hashes'][name]:
        raise ValueError(f'Forecast checksum mismatch for {file}')
    return np.load(file)


def selection(model,expected):
    result = json.loads((model.OUT/'rolling.json').read_text())['selected']
    if result != expected:
        raise ValueError(f'{model.OUT.name} selected {result}, expected {expected}')


def legacy_rolling(model,parameters,upstream,directory):
    history,hashes = [],{}
    for day in range(6,16):
        if day in (6,8,12):
            bank = model.train(day)
            if history:
                strength = model.strip.evaluation.scales(history)
        x,t,y = [model.onset.settled.load(day,k) for k in ('x','time','y')]
        name = f'rolling_{day:02d}.npy'
        p = model.read_p(day)
        q = checked(upstream,name).copy()
        features = model.signals(x,t,p,bank)
        for j,arm in enumerate(parameters['choices']):
            if day>=8 and arm>=0:
                q[...,model.TARGETS[j]] += (strength[arm,j]*features[...,arm,j]).astype(q.dtype)
        hashes[name] = save(directory,name,q)
        history.append(np.stack([[model.rel.ref.market.metric(p[...,k],y[...,k],features[...,a,j])
                                 for j,k in enumerate(model.TARGETS)] for a in range(len(model.ARMS))]))
    np.testing.assert_array_equal(parameters['strengths'],model.strip.evaluation.scales(history))
    return hashes


def train_stage(index,art):
    name,stream,base,expected = LAYERS[index-1]
    mod = importlib.import_module(name)
    # Each stage runs in its own process. The expanding-window fit and the
    # rolling reconstruction use identical day-level sufficient statistics.
    if name not in LEGACY:
        mod.moments = lru_cache(maxsize=12)(mod.moments)
    if hasattr(mod,'train_rolling'):
        mod.train_rolling()
    else:
        mod.strip.evaluation.rolling(mod)
    selection(mod,expected)
    directory = art/stream
    with np.load(mod.OUT/'weights.npz') as f:
        fit = dict(f)
    if name in LEGACY:
        hashes = legacy_rolling(mod,fit,art/base,directory)
    else:
        history,hashes = [],{}
        for d in range(6,16):
            inputs = mod.stage_streams(d,'rolling')
            if d in (8,12):
                coeff = (mod.fit_selected(history,expected) if hasattr(mod,'fit_selected')
                         else mod.fit(history)[mod.ARMS.index(expected['2'])])
            p = inputs[-1] if d<8 else mod.predict(inputs,coeff)
            file = f'rolling_{d:02d}.npy'
            hashes[file] = save(directory,file,p)
            history.append(mod.moments(d))
        refit = (mod.fit_selected(history,expected) if hasattr(mod,'fit_selected')
                 else mod.fit(history)[mod.ARMS.index(expected['2'])])
        np.testing.assert_array_equal(refit,fit['w'])
    manifest(directory,hashes)


def replay_stage(index,art):
    from version_paths import CACHE
    name,stream,base,expected = LAYERS[index-1]
    mod = importlib.import_module(name)
    directory = art/stream
    with np.load(mod.OUT/'weights.npz') as f:
        params = dict(f)
    hashes = {}
    for d in range(16,20):
        for kind in ('full','prefix'):
            file = f'{kind}_{d}.npy'
            upstream = checked(art/base,file)
            if name in LEGACY:
                x,t = [np.load(CACHE/f'day_{d:02d}_{k}.npy',mmap_mode='r')[:len(upstream)] for k in ('x','time')]
                p = mod.predict(x,t.astype(int),upstream,params)
            else:
                inputs = mod.stage_streams(d,kind)
                np.testing.assert_array_equal(inputs[-1],upstream)
                p = mod.predict(inputs,params if 'peer_graph' in params else params['w'])
            for k in range(3):
                if str(k) not in expected:
                    np.testing.assert_array_equal(p[...,k],upstream[...,k])
            if kind=='full':
                full = p
            elif not np.abs(p-full[:len(p)]).max()<1e-4:
                raise ValueError(f'Prefix mismatch in {stream} on day {d+1}')
            hashes[file] = save(directory,file,p)
    manifest(directory,hashes)


def run_range(args,mode):
    import subprocess
    if not 1<=args.start<=args.stop<=len(LAYERS):
        raise ValueError('Invalid stage range')
    if args.stage is not None:
        configure(args)
        task = train_stage if mode=='train' else replay_stage
        task(args.stage,args.run_dir.resolve()/'artifacts')
        return
    for i in range(args.start,args.stop+1):
        print(f'{mode} {i}/{len(LAYERS)} {LAYERS[i-1][0]}',flush=True)
        cmd = [sys.executable,'-u',str(HERE/f'{mode}.py'),'--run-dir',str(args.run_dir),
               '--prior-src',str(args.prior_src),'--stage',str(i)]
        if args.rolling:
            cmd.extend(['--rolling',str(args.rolling)])
        subprocess.run(cmd,check=True)


def range_parser(description):
    cli = arguments(description)
    cli.add_argument('--start',type=int,default=1)
    cli.add_argument('--stop',type=int,default=len(LAYERS))
    cli.add_argument('--stage',type=int,help=argparse.SUPPRESS)
    return cli
