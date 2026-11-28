"""Forecast the next block's rank-conditioned settlement errors from earlier settled blocks."""
import sys
from functools import lru_cache
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_stock_rank_posterior_v1 as prior

ref,tower,onset,rel,stages,joint=prior.ref,prior.tower,prior.onset,prior.rel,prior.stages,prior.joint
TARGETS=(2,)
ARMS=('historical_mean','four_persistent_modes','predicted_surface')
D=6
OUT=ref.OUT.parent/'dense_settlement_surface_dynamics_v1'
STAGES=(*ref.model.STAGES,'settlement_surface_dynamics')
BLOCK=120


def stage_streams(day,kind):
    raw,grid,p=prior.stage_streams(day,kind)
    end=6 if day<8 else 8 if day<12 else 12 if day<16 else 16
    return raw,grid,end,p


def sessions(raw,grid,p):
    code=tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        groups=joint.soft.memberships(q)
        pairs=groups.reshape(len(q),50,2,4,4)
        triple=(pairs[:,:,0].sum(-1)[...,None,None]*pairs[:,:,1,None,:,:]).reshape(len(q),50,64)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        t=np.arange(15,len(q),5)
        s=t-15
        valid=gap[t+1]==gap[s]
        change=cash[t]-cash[s]+q[t,:,0]-q[s,:,1]
        change=(change-(change*valid).sum(1,keepdims=True)/valid.sum(1,keepdims=True).clip(1)).clip(-3,3)
        mask=valid&(valid.sum(1,keepdims=True)>=25)
        observations=np.zeros(((len(q)+4)//5,64,2))
        observations[t//5,:,0]=np.einsum('tsd,ts->td',triple[s],change*mask)
        observations[t//5,:,1]=np.einsum('tsd,ts->td',triple[s],mask)
        yield a,b,groups,triple,gap,observations


def rates(stats,shrink):
    # Express all surfaces in the same units regardless of the block length.
    scaled=stats*(40./shrink)
    return joint.conditional_rates(scaled.reshape(4,4,4,2))[1]


def observe(state,observation):
    state*=np.exp(-5/np.array([120.,600.]))[:,None,None]
    state+=observation


def features(state):
    return np.concatenate((rates(state[0],12),rates(state[1],40)))


@lru_cache(maxsize=12)
def records(day):
    raw,grid,_,p=stage_streams(day,'rolling')
    x,y=[],[]
    for a,b,_,_,_,obs in sessions(raw,grid,p):
        state=np.zeros((2,64,2))
        for i,o in enumerate(obs):
            observe(state,o)
            # Every target interval begins strictly after the information cutoff, including its first mark.
            if i>=BLOCK//5 and i%(BLOCK//5)==0 and i+4+BLOCK//5<=len(obs):
                x.append(features(state))
                y.append(rates(obs[i+4:i+4+BLOCK//5].sum(0),12))
    return np.stack(x),np.stack(y)


def fit(end):
    arr=[records(d) for d in range(4,end)]
    x,y=[np.concatenate(part) for part in zip(*arr)]
    xm,ym=x.mean(0),y.mean(0)
    x=x-xm
    y=y-ym
    gram=x.T@x/len(x)
    val,vec=np.linalg.eigh(gram+.7*np.diag(gram.diagonal().clip(1e-6)))
    white=vec/np.sqrt(val.clip(1e-7))
    cross=white.T@(x.T@y/len(x))
    u,s,v=np.linalg.svd(cross,full_matrices=False)
    op=white@(u[:,:4]*s[:4])@v[:4]
    return dict(center=xm,mean=ym,op=op)


def design(streams):
    raw,grid,end,p=streams
    with np.load(OUT/f'filter_{end}.npz') as f:
        xm,ym,op=(f[k] for k in ('center','mean','op'))
    out=np.zeros((*p.shape[:2],D))
    for a,b,groups,triple,gap,obs in sessions(raw,grid,p):
        transition=np.zeros((2,16,64))
        state=np.zeros((2,64,2))
        for i,o in enumerate(obs):
            t=i*5
            observe(state,o)
            transition*=np.exp(-5/600.)
            for h in (20,40):
                if t>=h:
                    good=gap[t+1]==gap[t-h]
                    transition+=groups[t-h,good].transpose(1,2,0)@triple[t,good]
            marginal=transition.sum(1,keepdims=True)+.5
            counts=transition+64*marginal/marginal.sum(-1,keepdims=True)
            prob=counts/counts.sum(-1,keepdims=True)
            adjustment=((features(state)-xm)@op).clip(-1.5,1.5)
            values=np.stack((ym,adjustment,ym+adjustment))
            projected=prob@values.T
            z=np.einsum('tsji,jim->tsmj',groups[t:t+5],projected)
            out[a+t:min(a+t+5,b)]=(z-z.mean(1,keepdims=True)).reshape(len(z),50,D)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


weights=joint.weights


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    records.cache_clear()
    for end in (6,8,12,16):
        np.savez(OUT/f'filter_{end}.npz',**fit(end))
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
