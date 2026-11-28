"""Separate recent revisions of earlier forecast stages from persistent cross-stage information."""
import hashlib
import json
import sys

import numpy as np
from scipy.signal import lfilter

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_early_stage_curve_v1 as early
import prepare_dense_joint_stage_horizon_reference_v1 as ref

ROOT,tower,rel,onset = early.ROOT,early.tower,early.rel,early.onset
STAGES = ('settled','live_shared_rank','basket_release','overlapping_print')
OUT = ROOT/'dense_stage_revision_dynamics_v1'
TARGETS = (1,2)
ARMS = ('persistent_revisions','revision_velocity','confirmed_revisions')
# Three horizons of time filtering for each of two target channels and two spatial components.
SHAPE = (2,2,3,3)
D = int(np.prod(SHAPE))


def streams_with_grid(day,kind,names,reference):
    name = f'rolling_{day:02d}.npy' if kind=='rolling' else f'{kind}_{day}.npy'
    streams = []
    for directory in [ROOT/f'dense_{s}_verified_reference_v1' for s in names]+[reference]:
        path = directory/name
        hashes = json.loads((directory/'verified.json').read_text())['hashes']
        if name in hashes:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[name]
        else:
            assert kind=='rolling'
        streams.append(np.load(path))
    grid = onset.settled.load(day,'time')[:len(streams[-1])]
    return [grid,*streams]


def stage_streams(day,kind):
    return streams_with_grid(day,kind,STAGES,ref.OUT)


def moving(x,width):
    decay = np.exp(-1/width)
    return x[:1]+lfilter([1-decay],[1.,-decay],x-x[:1],axis=0)


def design(streams):
    grid,*forecasts = streams
    x = np.empty((*forecasts[-1].shape[:2],*SHAPE))
    for a,b in rel.fields.parent.sessions(grid):
        change = np.stack([s[a:b,:,1:].astype(float)-p[a:b,:,1:]
                           for s,p in zip(forecasts[1:-1],forecasts[:-2])],axis=-1)
        mean = change.mean(1,keepdims=True)
        for j,v in enumerate((mean,change-mean)):
            quick,slow = moving(v,4),moving(v,25)
            velocity = quick-slow
            agreement = np.tanh(velocity/(.002+moving(abs(velocity),60)))
            # A signed correction tied to persistence in the other horizon's revisions.
            other = v[:,:,::-1]
            sustained = np.abs((agreement*np.tanh(other/(.002+moving(abs(other),60)))).clip(0))
            x[a:b,:,:,j,:,0] = quick-v
            x[a:b,:,:,j,:,1] = velocity
            x[a:b,:,:,j,:,2] = velocity*sustained
    return x.reshape(len(grid),50,D)


def stage_moments(model,day):
    streams = model.stage_streams(day,'rolling')
    y = onset.settled.load(day,'y')
    x = model.design(streams).reshape(-1,model.D)
    out = []
    for k in model.TARGETS:
        v = np.column_stack((np.ones(len(x)),streams[-1][...,k].ravel(),y[...,k].ravel(),x))
        out.append(v.T@v)
    return np.stack(out)


def moments(day):
    return stage_moments(sys.modules[__name__],day)


def regularize(history,index,w,allowed):
    eligible = [r[index] for r in history if np.trace(r[index,3:,3:])/r[index,0,0]>1e-10]
    if not eligible:
        return w
    g = np.stack([m[1:,1:]/m[0,0]-np.outer(m[0,1:],m[0,1:])/m[0,0]**2 for m in eligible])
    price = g[:,2:,1]/(g[:,0,1]/g[:,0,0])[:,None]-g[:,2:,0]
    risk = g[:,2:,2:]
    for j,ids in enumerate(allowed):
        slopes = price[:,ids]-risk[:,ids,:]@w[j]
        avg = slopes.mean(0)
        steady = avg**3/(avg**2+3*slopes.var(0)/len(g)+1e-14)
        cov = risk.mean(0)[np.ix_(ids,ids)]
        w[j,ids] += np.linalg.solve(cov+4*np.diag(cov.diagonal().clip(1e-8)),steady)
    return w.clip(-.65,.65)


def weights(history,k):
    idx = TARGETS.index(k)
    grid = np.arange(D).reshape(SHAPE)
    w = np.zeros((3,D))
    allowed = []
    for j,prior in enumerate((.12,.09,.12)):
        w[j,grid[idx,:,:,j].ravel()] = prior
        allowed.append(grid[:,:,:,j].ravel())
    return regularize(history,idx,w,allowed)


def selected_weights(model,history,selected):
    w = np.zeros((model.D,len(model.TARGETS)))
    for key,name in selected.items():
        k = int(key)
        w[:,model.TARGETS.index(k)] = model.weights(history,k)[model.ARMS.index(name)]
    return w


def fit_selected(history,selected):
    return selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    p[...,1:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    train_rolling()
