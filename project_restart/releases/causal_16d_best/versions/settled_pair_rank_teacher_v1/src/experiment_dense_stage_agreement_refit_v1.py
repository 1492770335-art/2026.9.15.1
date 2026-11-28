"""Re-estimate the joint contribution of successive causal forecast stages on earlier forecast dates."""
from pathlib import Path
import hashlib
import json

import numpy as np
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_cross_panel_tower_readout_v1 as tower

from version_paths import ROOT as RUN_ROOT
ROOT = RUN_ROOT/'artifacts'
STAGES = ('basket_release','conditional_book_kernel','horizon_graph','jump_reward_ladder','overlapping_print')
ARMS = ('replicated_adjustment','joint_stage_refit','agreement_stage_refit')
OUT = ROOT/'dense_stage_agreement_refit_v1'
D = 10


def stage_streams(day,kind):
    name = f'rolling_{day:02d}.npy' if kind=='rolling' else f'{kind}_{day}.npy'
    streams = []
    for stage in STAGES:
        path = ROOT/f'dense_{stage}_verified_reference_v1'/name
        if kind!='rolling':
            expect = json.loads((path.parent/'verified.json').read_text())['hashes'][name]
            if hashlib.sha256(path.read_bytes()).hexdigest()!=expect:
                raise ValueError(f'Unverified forecast stream {path}')
        streams.append(np.load(path))
    return streams


def design(streams):
    diffs = np.stack([b[...,2].astype(float)-a[...,2] for a,b in zip(streams,streams[1:])],axis=2)
    common = diffs.mean(1,keepdims=True)
    relative = diffs-common
    def consensus(v):
        first = v[...,:2].sum(-1)
        last = v[...,2:].sum(-1)
        return np.where(first*last>0,np.sign(first)*np.minimum(abs(first),abs(last)),0.)
    return np.concatenate((np.broadcast_to(common,diffs.shape),relative,
                           np.broadcast_to(consensus(common),relative.shape[:2])[...,None],
                           consensus(relative)[...,None]),axis=2)


def moments(day):
    streams = stage_streams(day,'rolling')
    p = streams[-1][...,2]
    y = tower.src.onset.settled.load(day,'y')[...,2]
    x = design(streams)
    v = np.column_stack((np.ones(p.size),p.ravel(),y.ravel(),x.reshape(-1,D)))
    return v.T@v


def fit(history):
    w = np.zeros((3,D))
    # The first two rolling days have no stage differences. Start the two fitted paths
    # at a small common prior, then update it once earlier nonzero differences exist.
    w[0,-2:] = .4
    w[1,:8] = .10
    w[2,-2:] = .25
    eligible = [g for g in history if np.trace(g[3:,3:])/g[0,0]>1e-9]
    if not eligible:
        return w
    grams = np.stack([g[1:,1:]/g[0,0]-np.outer(g[0,1:],g[0,1:])/g[0,0]**2 for g in eligible])
    slope = grams[:,0,1]/grams[:,0,0]
    rhs = grams[:,2:,1]/slope[:,None]-grams[:,2:,0]
    for arm,ids in ((1,np.arange(8)),(2,np.arange(D))):
        g = grams.mean(0)[2:,2:][np.ix_(ids,ids)]
        prior = w[arm,ids]
        discrepancy = rhs[:,ids]-grams[:,2:,2:][:,ids][:,:,ids]@prior
        avg = discrepancy.mean(0)
        reliable = avg**3/(avg**2+2*discrepancy.var(0)/len(eligible)+1e-14)
        update = np.linalg.solve(g+3*np.diag(g.diagonal().clip(1e-8)),reliable)
        w[arm,ids] = np.clip(prior+update,-.65,.65)
    return w


def project(g,w):
    basis = np.zeros((3+D,4))
    basis[:3,:3] = np.eye(3)
    basis[3:,3] = w
    return basis.T@g@basis


def train_rolling():
    OUT.mkdir(exist_ok=True)
    hist = []
    results = {name:[] for name in ARMS}
    for d in range(6,16):
        if d in (8,12):
            bank = fit(hist)
        gram = moments(d)
        if d>=8:
            for name,w in zip(ARMS,bank):
                results[name].append(project(gram,w))
        hist.append(gram)
    score = tower.strip.evaluation.base.panel.score
    report = {name:score(r) for name,r in results.items()}
    good = [name for name,v in report.items() if min(v['folds']+v['omit_one'])>1e-12
            and sum(g>1e-12 for g in v['days'])>=5]
    chosen = max(good,key=lambda k:min(report[k]['folds'])) if good else None
    (OUT/'rolling.json').write_text(json.dumps(dict(selected={'2':chosen} if chosen else {},
                stages=STAGES,results=report),indent=2))
    if chosen:
        np.savez(OUT/'weights.npz',w=fit(hist)[ARMS.index(chosen)])
    print(chosen,{k:v['folds'] for k,v in report.items()},flush=True)


def predict(streams,weights):
    pred = streams[-1].copy()
    pred[...,2] += (design(streams)@weights).astype(pred.dtype)
    return pred


if __name__=='__main__':
    train_rolling()
