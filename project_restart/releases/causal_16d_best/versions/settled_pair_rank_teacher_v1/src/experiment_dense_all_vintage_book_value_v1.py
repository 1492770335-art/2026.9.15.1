"""Pool all newly settled five-tick vintages without multiplying their effective observation count."""
import sys
import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_online_book_value_curve_v1 as base

ref,tower,rel,onset,strip = base.ref,base.tower,base.rel,base.onset,base.strip
read_p,REFERENCE,TARGETS = base.read_p,base.REFERENCE,base.TARGETS
OUT = REFERENCE.parent/'dense_all_vintage_book_value_v1'
ARMS = ('pooled_bootstrap','discounted_successor','vintage_consensus')
train = base.train


def path(x,curve,move,ok):
    knots = curve@base.INTERPOLATE
    n = len(x)
    pos = move.cumsum(0)
    gaps = np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
    dim = x.shape[1]
    cov = np.zeros((dim,dim))
    rhs = np.zeros((dim,50,12,2))
    co = np.zeros_like(rhs)
    out = np.zeros((n,50,3,2))
    for t in range(5,n,5):
        due = np.arange(max(5,t-4),t+1)
        old = due-5
        issued = x[old]
        good = (gaps[due+1]==gaps[old])[...,None]
        td = pos[due]-pos[old]
        err = td[...,None]+np.pad(knots[due,:,:-1],((0,0),(0,0),(1,0)))-knots[old]
        successor = (x[due]@co.reshape(dim,-1)).reshape(len(due),50,12,2)
        future = np.pad(successor[:,:,:-1],((0,0),(0,0),(1,0),(0,0)))
        target = (err[...,None]+future*np.array([1.,.5])).clip(-3,3)*good[...,None]
        cov = .989*cov+issued.T@issued/5
        rhs = .989*rhs+(issued.T@target.reshape(len(due),-1)).reshape(rhs.shape)/5
        co = np.linalg.solve(cov+60*np.eye(dim),rhs.reshape(dim,-1)).reshape(rhs.shape)
        stop = min(n,t+5)
        for k,idx in enumerate((3,11)):
            y = (x[t:stop]@co[:,:,idx,:].reshape(dim,-1)).reshape(stop-t,50,2)
            out[t:stop,:,:2,k] = y
    # A change of sampling origin is a nuisance of the backup, so retain agreement with a staggered clock.
    if n>2:
        shifted = base.updates(x[2:],curve[2:],move[2:],ok[2:])[:,:,1]
        raw = out[2:,:,0]
        out[2:,:,2] = np.where(raw*shifted>0,np.sign(raw)*np.minimum(abs(raw),abs(shifted)),0.)
    return out


def signals(raw,grid,p,bank,scaler_values=None,code=None):
    out = np.zeros((*p.shape[:2],len(ARMS),len(TARGETS)))
    code = tower.curve.codec() if code is None else code
    for (a,b,x),(start,stop,m,ok) in zip(base.parent.features(raw,grid,p,scaler_values),tower.src.event.sessions(raw,grid)):
        assert (start,stop)==(a,b)
        q = p[a:b].astype(float)
        curve = tower.physical(q,code)
        update = path((x[:,:103]@bank).clip(-4,4),curve,m,ok)
        for k,target in enumerate(TARGETS):
            unit = code[4+target]*np.exp(curve[...,target]*code[0]/code[6])/code[6]
            for j in range(len(ARMS)):
                r,avg = base.angle.rotations(q[...,target],update[:,:,j,k]*unit)
                out[a:b,:,j,k] = r+avg
    return out


def predict(raw,grid,p,params):
    if 'enc_center' not in params:
        return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)
    z = signals(raw,grid,p,params['bank'],(params['enc_center'],params['enc_scale']),params['code'])
    q = p.copy()
    for i,j in enumerate(params['choices']):
        if j>=0:
            q[...,TARGETS[i]] += (z[...,j,i]*params['strengths'][j,i]).astype(q.dtype)
    return q


def train_rolling():
    import json
    strip.evaluation.rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        center,scale = base.parent.scaler()
        with np.load(OUT/'weights.npz') as f:
            params = dict(f)
        np.savez(OUT/'weights.npz',**params,enc_center=center,enc_scale=scale,code=tower.curve.codec())


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
