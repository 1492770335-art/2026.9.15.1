"""Estimate target-specific cash revisions from the other horizons' independent cross-stock directions."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_multistage_medium_portfolios_v1 as prior
import prepare_dense_multistage_medium_portfolios_reference_v1 as ref

tower,rel,onset,stages = prior.tower,prior.rel,prior.onset,prior.stages
TARGETS = (1,2)
ARMS = ('short_horizon_news','adjacent_horizon_news','joint_term_structure_news')
OUT = ref.OUT.parent/'dense_term_structure_stage_news_v1'
STAGES = (*prior.STAGES,'term_structure_stage_news')
D = 2*2*(len(prior.SOURCES)-1)


def stage_streams(day,kind):
    return stages.streams_with_grid(day,kind,prior.SOURCES,ref.OUT)


def design(streams):
    grid,*sources,p = streams
    code = tower.curve.codec()
    out = np.empty((*p.shape[:2],D))
    for a,b in rel.fields.parent.sessions(grid):
        end = tower.physical(p[a:b].astype(float),code)
        for j,(old,new) in enumerate(zip(sources,sources[1:])):
            diff = tower.physical(new[a:b].astype(float),code)-tower.physical(old[a:b].astype(float),code)
            diff -= diff.mean(1,keepdims=True)
            for i,k in enumerate(TARGETS):
                for h,src in enumerate((0,3-k)):
                    # Project against both companion revisions to isolate a source horizon's distinct direction.
                    others = [n for n in range(3) if n!=src]
                    ctrl = diff[:,:,others]
                    tr = ctrl.transpose(0,2,1)
                    cov = tr@ctrl
                    rr = .15*np.eye(2)*cov.diagonal(axis1=1,axis2=2)[:,None,:]+1e-10*np.eye(2)
                    y = diff[:,:,src]
                    specific = y-(ctrl@np.linalg.solve(cov+rr,tr@y[...,None]))[...,0]
                    # Shorter maturities enter later cumulatives once. For a longer source retain
                    # only the fraction of its interval covered by the requested earlier horizon.
                    duration = (5,20,60)
                    fraction = min(1.,duration[k]/duration[src])
                    fresh = specific-prior.recurrence(specific)
                    amount = fresh*fraction
                    col = i*8+2*j+h
                    out[a:b,:,col] = np.exp(end[:,:,k]*code[0]/code[6])*np.expm1(amount*code[0]/code[6])*code[4+k]/code[0]
    return out


def weights(history,k):
    i = TARGETS.index(k)
    ids = np.arange(i*8,(i+1)*8)
    cols = [ids[::2],ids[1::2],ids]
    w = np.zeros((3,D))
    for j,col in enumerate(cols):
        w[j,col] = (.12,.10,.07)[j]
    return stages.regularize(history,i,w,cols)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    p[...,1:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
