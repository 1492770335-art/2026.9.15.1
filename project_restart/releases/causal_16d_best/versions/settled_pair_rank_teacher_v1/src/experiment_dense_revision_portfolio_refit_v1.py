"""Refit groups of historical model revisions across days, with separate market and stock-relative exposure."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_settled_revision_amplitude_reference_v1 as ref

tower,rel,onset,stages=ref.model.tower,ref.model.rel,ref.model.onset,ref.model.stages
TARGETS=(0,1,2)
ARMS=('stock_relative','market','joint')
SOURCES=('settled','basket_release','all_vintage_book_value','maturity_transfer_of_live_prices','joint_rank_transition')
D=2*(len(SOURCES)-1)
OUT=ref.OUT.parent/'dense_revision_portfolio_refit_v1'
STAGES=(*ref.model.STAGES,'revision_portfolio_refit')


def stage_streams(day,kind):
    return stages.streams_with_grid(day,kind,SOURCES,ref.OUT)


def design(streams,k):
    _,*sources,p=streams
    delta=np.stack([b[...,k].astype(float)-a[...,k] for a,b in zip(sources,sources[1:])],axis=2)
    common=delta.mean(1,keepdims=True)
    return np.concatenate((delta-common,np.broadcast_to(common,delta.shape)),axis=2)


def moments(day):
    streams=stage_streams(day,'rolling')
    p=streams[-1].copy()
    if 8<=day<16:
        p[...,0]+=tower.src.prior.base.ref.short_market_changes()[day][:,None]
    y=onset.settled.load(day,'y')
    gs=[]
    for k in TARGETS:
        x=design(streams,k)
        r=np.column_stack((np.ones(len(p)*50),p[...,k].ravel(),y[...,k].ravel(),x.reshape(-1,D)))
        gs.append(r.T@r)
    return np.stack(gs)


def weights(history,k):
    # Each historical stream has identical values before the first expanding-window fit.
    # A fixed conservative initial exposure also defines predictions on the first development fold.
    n=D//2
    out=np.zeros((3,D))
    active=[r[k] for r in history if np.trace(r[k,3:,3:])/r[k,0,0]>1e-9]
    for j,ids in enumerate((np.arange(n),np.arange(n,D),np.arange(D))):
        prior=np.tile([.25,.25,.40,.5],2)[ids]
        out[j,ids]=prior
        if not active:
            continue
        arr=np.stack(active)
        g=arr[:,1:,1:]/arr[:,0,0,None,None]-arr[:,1:,0,None]*arr[:,None,0,1:]/arr[:,0,0,None,None]**2
        cov=g[:,2:,2:][:,ids][:,:,ids]
        grad=(g[:,2:,1]/(g[:,0,1]/g[:,0,0])[:,None]-g[:,2:,0])[:,ids]
        gradient=grad-cov@prior
        avg=gradient.mean(0)
        reliable=avg**2/(avg**2+2*gradient.var(0)/len(g)+1e-16)
        gram=cov.mean(0)
        reg=gram+1.5*np.diag(gram.diagonal().clip(1e-7))
        w=(prior+np.linalg.solve(reg,avg*reliable)).clip(-1.5,4.)
        # Bound the RMS size of the whole additional forecast relative to the incumbent.
        ratio=np.sqrt(max(w@gram@w,0.)/g[:,0,0].mean())
        out[j,ids]=w*min(1.,.10/max(ratio,1e-12))
    return out


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p=streams[-1].copy()
    for k in TARGETS:
        if np.any(w[:,k]):
            p[...,k]+=(design(streams,k)@w[:,k]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
