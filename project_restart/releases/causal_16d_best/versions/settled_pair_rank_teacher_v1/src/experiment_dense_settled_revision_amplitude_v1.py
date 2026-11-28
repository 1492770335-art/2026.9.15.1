"""Calibrate groups of previously selected revisions on non-overlapping, already paid price changes."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_joint_rank_transition_reference_v1 as ref

tower,rel,onset,stages=ref.model.tower,ref.model.rel,ref.model.onset,ref.model.stages
TARGETS=(0,1,2)
ARMS=('extra_recent_revisions','online_amplitude','independent_panel_amplitude')
SOURCES=('all_vintage_book_value','unexpired_quote_innovation','maturity_transfer_of_live_prices','paired_rank_cell_settlements')
D=3
OUT=ref.OUT.parent/'dense_settled_revision_amplitude_v1'
STAGES=(*ref.model.STAGES,'settled_revision_amplitude')
PANELS=np.random.default_rng(81385).permutation(50).reshape(2,25)


def stage_streams(day,kind):
    grid,*sources=stages.streams_with_grid(day,kind,SOURCES,ref.OUT)
    return [onset.settled.load(day,'x')[:len(grid)],grid,*sources]


def slopes(g):
    pp=max(g[0,0],1e-9)
    beta=((g[0,-1]+.02)/(pp+.02)).clip(.4,2.5)
    directions=g[1:-1,0]
    gram=g[1:-1,1:-1]-np.outer(directions,directions)/pp
    rhs=g[1:-1,-1]/beta-directions
    reg=gram+4*np.diag(gram.diagonal().clip(2e-5))
    return np.linalg.solve(reg,rhs).clip(-3.,3.)


def design(streams):
    raw,grid,*sources=streams
    p=sources[-1]
    code=tower.curve.codec()
    out=np.zeros((*p.shape[:2],D,3))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        for k,h in enumerate((5,20,60)):
            dx=np.stack([new[a:b,:,k].astype(float)-old[a:b,:,k] for old,new in zip(sources,sources[1:])],axis=2)
            dx-=dx.mean(1,keepdims=True)
            size=dx.shape[-1]+2
            bank=np.zeros((2,size,size))
            for t in range(0,len(m),h):
                s=t-h
                if s>=0:
                    good=gap[t+1]==gap[s]
                    realized=np.expm1((cash[t]-cash[s])*code[0]/code[6])*code[4+k]/code[0]
                    mat=np.column_stack((p[a+s,:,k],dx[s],realized))
                    decay=np.exp(-h/900.)
                    for j,ids in enumerate(PANELS):
                        v=mat[ids[good[ids]]]
                        if len(v)>=12:
                            v-=v.mean(0)
                            bank[j]=decay*bank[j]+(1-decay)*(v.T@v)/len(v)
                pooled=slopes(bank.mean(0))
                left,right=[slopes(g) for g in bank]
                both=np.where(left*right>0,np.sign(left)*np.minimum(abs(left),abs(right)),0)
                z=dx[t:t+h]
                out[a+t:min(a+t+h,b),:,:,k]=np.stack((z[...,-2:].sum(-1),z@pooled,z@both),axis=2)
    return out


def moments(day):
    streams=stage_streams(day,'rolling')
    x=design(streams)
    p=streams[-1].copy()
    if 8<=day<16:
        p[...,0]+=tower.src.prior.base.ref.short_market_changes()[day][:,None]
    y=onset.settled.load(day,'y')
    rows=[]
    for k in TARGETS:
        r=np.column_stack((np.ones(len(p)*50),p[...,k].ravel(),y[...,k].ravel(),x[...,k].reshape(-1,D)))
        rows.append(r.T@r)
    return np.stack(rows)


def weights(history,k):
    return stages.regularize(history,k,.5*np.eye(D),[np.array([i]) for i in range(D)])


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    x=design(streams)
    for k in TARGETS:
        if np.any(w[:,k]):
            p[...,k]+=(x[...,k]@w[:,k]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
