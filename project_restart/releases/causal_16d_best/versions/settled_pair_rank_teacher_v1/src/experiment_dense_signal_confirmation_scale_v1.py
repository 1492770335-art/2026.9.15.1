"""Recalibrate long-forecast magnitude using prior paid observations from similar book and price conditions."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_signed_mark_gates_v1 as base

ref,tower,onset,rel,stages=base.ref,base.tower,base.onset,base.rel,base.stages
TARGETS=(2,)
ARMS=('fully_paid','early_repricing','replicated_calibration')
D=6
OUT=ref.OUT.parent/'dense_signal_confirmation_scale_v1'
STAGES=(*ref.model.STAGES,'signal_confirmation_scale')
PANELS=np.random.default_rng(21351).permutation(50).reshape(2,25)


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[p]


def bins(value):
    grade=np.clip(value+1,0,2)
    return np.stack(((1-grade).clip(0),1-np.abs(grade-1),(grade-1).clip(0)),axis=2)


def relative(x):
    return x-x.mean(1,keepdims=True)


def unit(x):
    return np.tanh(x/(.025+np.sqrt(stages.moving(x*x,100))))


def conditions(raw,q,cash):
    pred=relative(q[...,2])
    s=unit(pred)
    spread=(np.tanh(.6*np.arcsinh(raw[:,:,[41,50,54]].astype(float)))-
            np.tanh(.6*np.arcsinh(raw[:,:,[42,51,55]].astype(float))))
    book=unit(relative(spread.mean(2)))
    t=np.arange(len(q))
    price=unit(relative(cash-cash[(t-20).clip(0)]))
    middle=unit(relative(q[...,1]))
    # Both contexts share the same forecast-strength axis; the second axis measures agreement.
    size=bins(2*abs(s)-1)
    gates=np.stack((bins(s*.5*(book+price)),bins(s*middle)),axis=2)
    return pred,(size[:,:,None,:,None]*gates[:,:,:,None,:]).reshape(len(q),50,2,9)


def design(streams):
    raw,grid,p=streams
    code=tower.curve.codec()
    out=np.zeros((*p.shape[:2],D))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        x,g=conditions(raw[a:b],q,cash)
        stats=np.zeros((2,2,2,9,2))
        for t in range(0,len(q),5):
            stats*=np.exp(-5/700.)
            for j,h in enumerate((60,40)):
                s=t-h
                if s<0:
                    continue
                mask=gap[t+1]==gap[s]
                y=cash[t]-cash[s]
                if j:
                    y+=q[t,:,1]
                for half,ids in enumerate(PANELS):
                    names=ids[mask[ids]]
                    if len(names)<15:
                        continue
                    z=x[s,names]-x[s,names].mean()
                    target=y[names]-y[names].mean()
                    v=np.stack((z*target,z*z),axis=1)
                    stats[j,half]+=np.einsum('shi,sv->hiv',g[s,names],v)
            rhs,risk=np.moveaxis(stats,-1,0)
            avg=rhs.sum(-1,keepdims=True)/(risk.sum(-1,keepdims=True)+.001)
            slopes=(rhs-avg*risk)/(risk+4.)
            left,right=slopes[0]
            shared=np.sign(left)*np.minimum(abs(left),abs(right))*(left*right>0)
            coefficient=np.stack((slopes[0].mean(0),slopes[1].mean(0),shared))
            change=x[t:t+5,:,None,None]*np.einsum('bshi,mhi->bsmh',g[t:t+5],coefficient)
            out[a+t:min(a+t+5,b)]=relative(change).reshape(len(change),50,D)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def weights(history,k):
    return stages.regularize(history,0,np.zeros((3,D)),np.arange(D).reshape(3,2))


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
