"""Value changes to stock pairs separately by crossing, persistence and confirmation at a nearer horizon."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_quantile_shape_revision_v1 as parent

ref,tower,onset,rel,stages=parent.ref,parent.tower,parent.onset,parent.rel,parent.stages
stage_streams=parent.stage_streams
TARGETS=(2,)
ARMS=('local_pair_revisions','surviving_crossings','near_confirmed_crossings')
D=24
OUT=ref.OUT.parent/'dense_pairwise_stage_crossings_v1'
STAGES=(*ref.model.STAGES,'pairwise_stage_crossings')


def gaps(x):
    return x[:,:,None]-x[:,None,:]


def design(streams):
    grid,*ps,p=streams
    out=np.zeros((*p.shape[:2],D))
    for start in range(0,len(grid),64):
        sl=slice(start,start+64)
        last=gaps(p[sl,:,2].astype(float))
        signals=[]
        for left,right in zip(ps,ps[1:]):
            old=gaps(left[sl,:,2].astype(float))
            new=gaps(right[sl,:,2].astype(float))
            near=gaps(right[sl,:,1].astype(float))
            unit=.01+np.std(right[sl,:,2],axis=1)[:,None,None]
            closeness=np.exp(-np.minimum(abs(old),abs(new))/(.25*unit))
            # Near ties carry partial votes so numerical differences in the
            # upstream forecasts do not abruptly switch a whole pair's weight.
            width=.03*unit+.001
            direction=np.tanh(new/width)
            crossed=.5*(1.-np.tanh(old/width)*direction)
            magnitude=(new-old)*closeness
            final_agrees=.5*(1.+direction*np.tanh(last/width))
            near_agrees=.5*(1.+direction*np.tanh(near/(.03*np.std(right[sl,:,1],axis=1)[:,None,None]+.001)))
            local=closeness.sum(2).clip(1)
            def portfolio(mask):
                a=(magnitude*mask).sum(2)/local
                return a-a.mean(1,keepdims=True)
            signals.append([portfolio(crossed),portfolio(1-crossed),portfolio(crossed*final_agrees),
                            portfolio(crossed*(1-final_agrees)),portfolio(crossed*near_agrees),
                            portfolio(crossed*(1-near_agrees))])
        z=np.stack(signals,axis=2).transpose(1,3,2,0)
        out[sl]=z.reshape(len(z),50,D)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def weights(history,k):
    idx=np.arange(D).reshape(4,6)
    prior=np.zeros((3,D))
    groups=[]
    for j in range(3):
        first,second=idx[:,2*j],idx[:,2*j+1]
        prior[j,first]=.15
        prior[j,second]=.04
        groups.append(np.r_[first,second])
    return stages.regularize(history,0,prior,groups)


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
