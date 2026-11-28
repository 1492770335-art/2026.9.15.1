"""Adapt rank destination probabilities and settlement errors to each stock's observed session history."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_revision_portfolio_refit_reference_v1 as ref
import experiment_dense_joint_rank_transition_v1 as joint

tower,onset,rel,stages,soft=joint.tower,joint.onset,joint.rel,joint.stages,joint.soft
TARGETS=(2,)
ARMS=('stock_destination_frequency','stock_settlement_payoff','joint_stock_posterior')
D=6
OUT=ref.OUT.parent/'dense_stock_rank_posterior_v1'
STAGES=(*ref.model.STAGES,'stock_rank_posterior')


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[p]


def design(streams):
    raw,grid,p=streams
    code=tower.curve.codec()
    out=np.zeros((*p.shape[:2],D))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        g=soft.memberships(q)
        pairs=g.reshape(len(q),50,2,4,4)
        triple=(pairs[:,:,0].sum(-1)[...,None,None]*pairs[:,:,1,None,:,:]).reshape(len(q),50,64)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        trans=np.zeros((2,16,64))
        freq=np.zeros((50,64))
        stats=np.zeros((50,64,2))
        decay=np.exp(-5/600.)
        for t in range(0,len(q),5):
            freq=decay*freq+triple[t]*ok[t,:,None]
            stats*=decay
            trans*=decay
            s=t-15
            if s>=0:
                good=gap[t+1]==gap[s]
                if good.sum()>=25:
                    change=cash[t]-cash[s]+q[t,:,0]-q[s,:,1]
                    err=(change[good]-change[good].mean()).clip(-3,3)
                    stats[good,:,0]+=triple[s,good]*err[:,None]
                    stats[good,:,1]+=triple[s,good]
            for h in (20,40):
                if t>=h:
                    good=gap[t+1]==gap[t-h]
                    trans+=g[t-h,good].transpose(1,2,0)@triple[t,good]
            marginal=trans.sum(1,keepdims=True)+.5
            counts=trans+64*marginal/marginal.sum(-1,keepdims=True)
            prob=counts/counts.sum(-1,keepdims=True)
            pooled=joint.conditional_rates(stats.sum(0).reshape(4,4,4,2))[1]
            # Use an empirical prior equivalent to 40 observations for stock occupancy.
            base_freq=freq.sum(0)+1
            base_freq/=base_freq.sum()
            stock_freq=(freq+40*base_freq)/(freq.sum(1,keepdims=True)+40)
            ratio=(stock_freq/base_freq).clip(.25,4)
            local=(stats[...,0]-stats[...,1]*pooled)/(stats[...,1]+12)
            # Remove a stock's unconditional settlement bias to isolate state-dependence.
            local-=(stock_freq*local).sum(1,keepdims=True)
            dest=np.einsum('bsji,jid->bsjd',g[t:t+5],prob,optimize=True)
            posterior=dest*ratio[None,:,None,:]
            posterior/=posterior.sum(-1,keepdims=True)
            shift=(posterior-dest)@pooled
            paid=np.einsum('bsjd,sd->bsj',dest,local)
            both=shift+np.einsum('bsjd,sd->bsj',posterior,local)
            z=np.concatenate((shift,paid,both),axis=2)
            out[a+t:min(a+t+5,b)]=z-z.mean(1,keepdims=True)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


weights=joint.weights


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
