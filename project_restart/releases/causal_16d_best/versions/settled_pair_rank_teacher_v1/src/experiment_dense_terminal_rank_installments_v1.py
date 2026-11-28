"""Project each remaining five-tick settlement error to its forecast origin at the correct expiry."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_soft_rank_transition_reference_v1 as ref

soft=ref.model
tower,rel,onset,stages=soft.tower,soft.rel,soft.onset,soft.stages
TARGETS=(1,2)
ARMS=('last_five_tick_error','current_twenty_tick_mark','missing_settlement_terms')
D=6
OUT=ref.OUT.parent/'dense_terminal_rank_installments_v1'
STAGES=(*soft.STAGES,'terminal_rank_installments')


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[p]


def design(streams):
    raw,grid,p=streams
    code=tower.curve.codec()
    out=np.zeros((*p.shape[:2],D,2))
    lags=(15,35,55)
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        groups=soft.memberships(q)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        trans=np.zeros((3,2,16,16))
        stats=np.zeros((2,2,16,2))
        for t in range(0,len(q),5):
            decay=np.exp(-5/600.)
            stats*=decay
            trans*=decay
            for i,h in enumerate(lags):
                s=t-h
                if s>=0:
                    good=gap[t+1]==gap[s]
                    trans[i]+=groups[s,good].transpose(1,2,0)@groups[t,good].transpose(1,0,2)
            for j,h in enumerate((5,15)):
                s=t-h
                if s<0:
                    continue
                good=gap[t+1]==gap[s]
                if good.sum()<25:
                    continue
                error=cash[t]-cash[s]-q[s,:,j]
                if j==1:
                    error+=q[t,:,0]
                err=(error[good]-error[good].mean()).clip(-3,3)
                stats[j,...,0]+=np.einsum('sji,s->ji',groups[s,good],err)
                stats[j,...,1]+=groups[s,good].sum(0)
            marginal=trans.sum(2,keepdims=True)+1
            counts=trans+32*marginal/marginal.sum(-1,keepdims=True)
            prob=counts/counts.sum(-1,keepdims=True)
            short,mark=stats[...,0]/(stats[...,1]+120)
            legs=np.einsum('ljxy,jy->ljx',prob,short)
            for j,tail in enumerate((legs[0],legs.sum(0))):
                values=np.stack((tail,mark,tail+mark))
                effect=np.einsum('tsjx,mjx->tsmj',groups[t:t+5],values)
                z=(effect-effect.mean(1,keepdims=True)).reshape(len(effect),50,D)
                out[a+t:min(a+t+5,b),:,:,j]=z
    return out


def moments(day):
    streams=stage_streams(day,'rolling')
    x=design(streams)
    p=streams[-1]
    y=onset.settled.load(day,'y')
    rows=[]
    for j,k in enumerate(TARGETS):
        r=np.column_stack((np.ones(len(p)*50),p[...,k].ravel(),y[...,k].ravel(),x[...,j].reshape(-1,D)))
        rows.append(r.T@r)
    return np.stack(rows)


def weights(history,k):
    return stages.regularize(history,TARGETS.index(k),np.zeros((3,D)),np.arange(D).reshape(3,2))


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
