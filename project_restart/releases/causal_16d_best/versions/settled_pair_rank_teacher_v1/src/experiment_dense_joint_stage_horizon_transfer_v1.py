"""Fit cross-horizon transfers between staged forecast improvements on earlier rolling days."""
import hashlib
import json
import numpy as np

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_stage_agreement_refit_v1 as stages
import prepare_dense_stage_agreement_reference_v1 as ref

OUT = stages.ROOT/'dense_joint_stage_horizon_transfer_v1'
ARMS = ('own_stage_changes','cross_target_stage_changes','joint_stage_changes')
TARGETS = (1,2)
D = 16
STAGES = stages.STAGES
ROOT = stages.ROOT
tower = stages.tower
rel,onset = tower.rel,tower.src.onset


def stage_streams(d,kind):
    streams = stages.stage_streams(d,kind)
    name = f'rolling_{d:02d}.npy' if kind=='rolling' else f'{kind}_{d}.npy'
    path = ref.OUT/name
    manifest = json.loads((ref.OUT/'verified.json').read_text())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==manifest['hashes'][name]
    return streams+[np.load(path)]


def design(streams):
    xs = []
    for target in TARGETS:
        delta = np.stack([b[...,target].astype(float)-a[...,target]
                          for a,b in zip(streams[:4],streams[1:5])],axis=2)
        common = delta.mean(1,keepdims=True)
        xs.extend((np.broadcast_to(common,delta.shape),delta-common))
    return np.concatenate(xs,axis=2)


def moments(day):
    streams = stage_streams(day,'rolling')
    y = onset.settled.load(day,'y')
    x = design(streams).reshape(-1,D)
    return np.stack([v.T@v for k in TARGETS for v in [np.column_stack((
        np.ones(len(x)),streams[-1][...,k].ravel(),y[...,k].ravel(),x))]])


def weights(history,k):
    idx = TARGETS.index(k)
    same = np.arange(idx*8,(idx+1)*8)
    other = np.arange((1-idx)*8,(2-idx)*8)
    w = np.zeros((3,D))
    # Limit the new Y3 readout to transfers from Y2 after the previous independent Y3 refit.
    if k==1:
        w[0,same] = .1
        w[2,same] = .1
    w[1,other] = .08
    w[2,other] = .08
    grams = [r[idx] for r in history if np.trace(r[idx,3:,3:])/r[idx,0,0]>1e-9]
    if not grams:
        return w
    g = np.stack([m[1:,1:]/m[0,0]-np.outer(m[0,1:],m[0,1:])/m[0,0]**2 for m in grams])
    v = g[:,2:,2:]
    price = g[:,2:,1]/(g[:,0,1]/g[:,0,0])[:,None]-g[:,2:,0]
    for j,ids in enumerate((same,other,np.arange(D))):
        gain = price[:,ids]-v[:,ids,:]@w[j]
        avg = gain.mean(0)
        stable = avg**3/(avg**2+3*gain.var(0)/len(g)+1e-14)
        cov = v.mean(0)[np.ix_(ids,ids)]
        w[j,ids] = np.clip(w[j,ids]+np.linalg.solve(cov+4*np.diag(cov.diagonal().clip(1e-8)),stable),-.5,.5)
    return w


def project(m,w):
    basis = np.zeros((3+D,4))
    basis[:3,:3] = np.eye(3)
    basis[3:,3] = w
    return basis.T@m@basis


def fit_selected(history,selected):
    out = np.zeros((D,2))
    for key,name in selected.items():
        k = int(key)
        out[:,TARGETS.index(k)] = weights(history,k)[ARMS.index(name)]
    return out


def train_rolling():
    OUT.mkdir(exist_ok=True)
    history = []
    rows = {k:{a:[] for a in ARMS} for k in TARGETS}
    for day in range(6,16):
        if day in (8,12):
            bank = [weights(history,k) for k in TARGETS]
        g = moments(day)
        if day>=8:
            for i,k in enumerate(TARGETS):
                for name,w in zip(ARMS,bank[i]):
                    rows[k][name].append(project(g[i],w))
        history.append(g)
    score = tower.strip.evaluation.base.panel.score
    results = {str(k):{name:score(r) for name,r in arms.items()} for k,arms in rows.items()}
    selected = {}
    for k,r in results.items():
        eligible = [a for a,v in r.items() if min(v['folds']+v['omit_one'])>1e-12
                    and sum(n>1e-12 for n in v['days'])>=5]
        if eligible:
            selected[k] = max(eligible,key=lambda a:min(r[a]['folds']))
    (OUT/'rolling.json').write_text(json.dumps(dict(selected=selected,results=results),indent=2))
    if selected:
        np.savez(OUT/'weights.npz',w=fit_selected(history,selected))
    print(selected,{k:{a:v['folds'] for a,v in r.items()} for k,r in results.items()},flush=True)


def predict(streams,w):
    p = streams[-1].copy()
    p[...,1:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    train_rolling()
