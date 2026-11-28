"""Carry verified short-horizon updates into longer maturities using their observed persistence across forecasts."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_staggered_forward_roll_prices_reference_v1 as ref

live=ref.model.live
tower,rel,onset,stages=live.tower,live.rel,live.onset,live.stages
TARGETS=(1,2)
ARMS=('current_installment','projected_later_installments','replicated_later_installments')
STAGES=(*ref.model.STAGES,'maturity_transfer_of_live_prices')
OUT=ref.OUT.parent/'dense_maturity_transfer_of_live_prices_v1'
D=3


def stage_streams(day,kind):
    return stages.streams_with_grid(day,kind,('unexpired_quote_innovation','live_forward_roll_prices'),ref.OUT)


def project(change,k):
    h,segments=((5,4),(20,3))[k]
    n=len(change)
    z=change[...,k]
    out=np.zeros((n,50,D))
    out[...,0]=z
    banks=np.zeros((2,segments-1,2))
    for t in range(0,n,5):
        for j in range(1,segments):
            if t<j*h:
                continue
            past=z[t-j*h]
            for g,ids in enumerate(live.GROUPS):
                left=past[ids]-past[ids].mean()
                right=z[t,ids]-z[t,ids].mean()
                banks[g,j-1]=.965*banks[g,j-1]+.035*np.array([left@right,left@left])/len(left)
        xy,xx=np.moveaxis(banks,-1,0)
        coef=(xy/(xx+3e-7)).clip(-1,1)
        avg=(xy.mean(0)/(xx.mean(0)+3e-7)).clip(-1,1)
        shared=np.sign(coef[0])*np.minimum(abs(coef[0]),abs(coef[1]))*(coef[0]*coef[1]>0)
        out[t:t+5,:,1]=z[t:t+5]*avg.sum()
        out[t:t+5,:,2]=z[t:t+5]*shared.sum()
    return out


def design(streams):
    grid,old,medium,p=streams
    code=tower.curve.codec()
    out=np.zeros((*p.shape[:2],D,2))
    for a,b in rel.fields.parent.sessions(grid):
        q=tower.physical(p[a:b].astype(float),code)
        mid=tower.physical(medium[a:b].astype(float),code)
        original=tower.physical(old[a:b].astype(float),code)
        changes=np.stack((q[...,0]-mid[...,0],mid[...,1]-original[...,1]),axis=2)
        changes-=changes.mean(1,keepdims=True)
        for j,k in enumerate(TARGETS):
            v=project(changes,j)
            # Remove a contemporaneous repricing along the incumbent's target portfolio.
            own=q[...,k]-q[...,k].mean(1,keepdims=True)
            v-=own[...,None]*(v*own[...,None]).sum(1,keepdims=True)/((own**2).sum(1)[:,None,None]+1e-9)
            out[a:b,:,:,j]=np.exp(q[...,k,None]*code[0]/code[6])*np.expm1(v*code[0]/code[6])*code[4+k]/code[0]
    return out


def moments(day):
    streams=stage_streams(day,'rolling')
    x=design(streams)
    y=onset.settled.load(day,'y')
    p=streams[-1]
    rows=[]
    for j,k in enumerate(TARGETS):
        v=np.column_stack((np.ones(p.shape[0]*50),p[...,k].ravel(),y[...,k].ravel(),x[...,j].reshape(-1,D)))
        rows.append(v.T@v)
    return np.stack(rows)


def weights(history,k):
    return stages.regularize(history,TARGETS.index(k),.15*np.eye(D),[np.array([j]) for j in range(D)])


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    x=design(streams)
    for j,k in enumerate(TARGETS):
        if np.any(w[:,j]):
            p[...,k]+=(x[...,j]@w[:,j]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
