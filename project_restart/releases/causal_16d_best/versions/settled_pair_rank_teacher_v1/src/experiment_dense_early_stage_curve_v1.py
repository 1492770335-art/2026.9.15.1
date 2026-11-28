"""Pool early revisions to each forecast horizon by common and stock-specific components."""
import hashlib
import json
import numpy as np

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_joint_stage_horizon_transfer_v1 as prev
import prepare_dense_joint_stage_horizon_reference_v1 as ref

ROOT, tower, rel, onset = prev.ROOT, prev.tower, prev.rel, prev.onset
OUT = ROOT/'dense_early_stage_curve_v1'
STAGES = ('live_shared_rank','dual_clock','distal_online_angles','live_barrier','basket_release')
TARGETS = (1,2)
ARMS = ('same_horizon','shared_curve','consensus_curve')
D = 16


def stage_streams(day,kind):
    name = f'rolling_{day:02d}.npy' if kind=='rolling' else f'{kind}_{day}.npy'
    streams = []
    for directory in [ROOT/f'dense_{name}_verified_reference_v1' for name in STAGES]+[ref.OUT]:
        path = directory/name
        hashes = json.loads((directory/'verified.json').read_text())['hashes']
        if name in hashes:
            assert hashlib.sha256(path.read_bytes()).hexdigest()==hashes[name]
        else:
            assert kind=='rolling'
        streams.append(np.load(path))
    return streams


design = prev.design


def moments(day):
    streams = stage_streams(day,'rolling')
    y = onset.settled.load(day,'y')
    x = design(streams).reshape(-1,D)
    return np.stack([v.T@v for target in TARGETS for v in [np.column_stack((
        np.ones(len(x)),streams[-1][...,target].ravel(),y[...,target].ravel(),x))]])


def weights(history,k):
    target = TARGETS.index(k)
    same = np.arange(8*target,8*(target+1))
    w = np.zeros((3,D))
    w[0,same] = .10
    w[1,same] = .10
    w[1,np.arange((1-target)*8,(2-target)*8)] = .045
    w[2,same] = .075
    eligible = [r[target] for r in history if np.trace(r[target,3:,3:])/r[target,0,0]>1e-9]
    if not eligible:
        return w
    g = np.stack([m[1:,1:]/m[0,0]-np.outer(m[0,1:],m[0,1:])/m[0,0]**2 for m in eligible])
    v = g[:,2:,2:]
    rhs = g[:,2:,1]/(g[:,0,1]/g[:,0,0])[:,None]-g[:,2:,0]
    for j,ids in enumerate((same,np.arange(D),np.arange(D))):
        slopes = rhs[:,ids]-v[:,ids,:]@w[j]
        avg = slopes.mean(0)
        robust = avg**3/(avg**2+3*slopes.var(0)/len(g)+1e-14)
        cov = v.mean(0)[np.ix_(ids,ids)]
        scaled = np.linalg.solve(cov+3*np.diag(cov.diagonal().clip(1e-8)),robust)
        if j==2:
            sd = cov.diagonal().clip(1e-7)**.5
            # Neighbor stages share an amplitude if their normalized score slopes have the same sign.
            group = (scaled*sd).reshape(4,4)
            center = np.median(group,axis=1,keepdims=True)
            scaled = np.where(group*center>0,np.sign(center)*np.minimum(abs(group),2*abs(center)),0.).ravel()/sd
        w[j,ids] = np.clip(w[j,ids]+scaled,-.65,.65)
    return w


def fit_selected(history,selected):
    w = np.zeros((D,2))
    for key,name in selected.items():
        k = int(key)
        w[:,TARGETS.index(k)] = weights(history,k)[ARMS.index(name)]
    return w


def run_rolling(model):
    model.OUT.mkdir(exist_ok=True)
    history = []
    rows = {k:{a:[] for a in model.ARMS} for k in model.TARGETS}
    for day in range(6,16):
        if day in (8,12):
            bank = [model.weights(history,k) for k in model.TARGETS]
        g = model.moments(day)
        if day>=8:
            for i,k in enumerate(model.TARGETS):
                for name,w in zip(model.ARMS,bank[i]):
                    basis = np.zeros((len(w)+3,4))
                    basis[:3,:3] = np.eye(3)
                    basis[3:,3] = w
                    rows[k][name].append(basis.T@g[i]@basis)
        history.append(g)
    score = tower.strip.evaluation.base.panel.score
    results = {str(k):{name:score(r) for name,r in arms.items()} for k,arms in rows.items()}
    selected = {}
    for k,r in results.items():
        eligible = [a for a,v in r.items() if min(v['folds']+v['omit_one'])>1e-12
                    and sum(n>1e-12 for n in v['days'])>=5]
        if eligible:
            selected[k] = max(eligible,key=lambda a:min(r[a]['folds']))
    (model.OUT/'rolling.json').write_text(json.dumps(dict(selected=selected,results=results),indent=2))
    if selected:
        np.savez(model.OUT/'weights.npz',w=model.fit_selected(history,selected))
    print(selected,{k:{a:v['folds'] for a,v in r.items()} for k,r in results.items()},flush=True)


def train_rolling():
    import sys
    run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    p[...,1:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    train_rolling()
