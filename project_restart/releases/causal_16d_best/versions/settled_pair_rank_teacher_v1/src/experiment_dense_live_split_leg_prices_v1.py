"""Estimate and replicate the conditional return of near and distal Y3 legs at their own settlement times."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_live_forward_roll_prices_reference_v1 as ref

live=ref.model
roll,tower,rel,onset,stages=live.roll,live.tower,live.rel,live.onset,live.stages
TARGETS=(2,)
ARMS=('distal_only','both_legs','aligned_legs')
STAGES=(*live.STAGES,'live_split_leg_prices')
OUT=ref.OUT.parent/'dense_live_split_leg_prices_v1'
D=3


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[p]


def consensus(x,y):
    return np.sign(x)*np.minimum(abs(x),abs(y))*(x*y>0)


def leg_slopes(mat):
    risk=mat[:-1,:-1]
    return np.linalg.solve(risk+2*np.diag(risk.diagonal().clip(.004)),mat[:-1,-1]).clip(-.5,.5)


def design(streams):
    raw,grid,p=streams
    x=roll.design(streams)
    out=np.zeros((*p.shape[:2],D))
    code=tower.curve.codec()
    bank=np.zeros((2,2,roll.D+1,roll.D+1))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        path=m.cumsum(0)
        gap=np.vstack((np.zeros(50),(~ok).cumsum(0)))
        for now in range(0,len(q),20):
            for j,(start,end) in enumerate(((0,20),(20,60))):
                s=now-end
                if s<0 or s%(end-start)!=0:
                    continue
                good=gap[now+1]==gap[s]
                target=path[now]-path[s+start]
                forecast=q[s,:,1] if j==0 else q[s,:,2]-q[s,:,1]
                values=np.column_stack((x[a+s],target-forecast))
                for g,ids in enumerate(live.GROUPS):
                    rows=values[ids[good[ids]]]
                    if len(rows)>=12:
                        centered=rows-rows.mean(0)
                        bank[j,g]=.94*bank[j,g]+.06*(centered.T@centered)/len(rows)
            sl=slice(a+now,min(a+now+20,b))
            near,far=[consensus(x[sl]@leg_slopes(left),x[sl]@leg_slopes(right)) for left,right in bank]
            vals=np.stack((far,near+far,consensus(near,far)),axis=2)
            out[sl]=vals-vals.mean(1,keepdims=True)
    return out


def weights(history,k):
    return stages.regularize(history,0,np.zeros((D,D)),[np.array([i]) for i in range(D)])


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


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
