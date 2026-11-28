"""Transfer persistent medium-horizon changes after projecting out each stage's long-horizon change."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_medium_cash_calibration_v1 as current

ref,tower,rel,onset,stages = current.ref,current.tower,current.rel,current.onset,current.stages
SOURCES = ('settled','live_shared_rank','basket_release','replica_release','all_vintage_book_value')
OUT = ref.OUT.parent/'dense_multistage_medium_portfolios_v1'
STAGES = (*current.prior.STAGES,'multistage_medium_portfolios')
TARGETS = (2,)
ARMS = ('persistent_stage_changes','independent_stage_changes','agreement_of_stages')
D = 2*(len(SOURCES)-1)+1


def stage_streams(day,kind):
    return stages.streams_with_grid(day,kind,SOURCES,ref.OUT)


def recurrence(q):
    overlaps = []
    t = np.arange(len(q))
    for ages in ((5,10),(20,40)):
        lagged = np.stack([q[(t-h).clip(0)]*(t>=h)[:,None] for h in ages],axis=2)
        tr = lagged.transpose(0,2,1)
        gram = tr@lagged
        ridge = .25*np.eye(2)*gram.diagonal(axis1=1,axis2=2)[:,None,:]+1e-10*np.eye(2)
        overlaps.append((lagged@np.linalg.solve(gram+ridge,tr@q[...,None]))[...,0])
    return .5*(overlaps[0]+overlaps[1])


def design(streams):
    grid,*sources,p = streams
    code = tower.curve.codec()
    out = np.empty((*p.shape[:2],D))
    for a,b in rel.fields.parent.sessions(grid):
        portfolio = []
        for old,new in zip(sources,sources[1:]):
            change = tower.physical(new[a:b].astype(float),code)-tower.physical(old[a:b].astype(float),code)
            change -= change.mean(1,keepdims=True)
            medium,far = change[...,1],change[...,2]
            near_only = medium-far*((far*medium).sum(1,keepdims=True)/(1e-8+(far**2).sum(1,keepdims=True)))
            common = recurrence(near_only)
            portfolio.extend((common,near_only-common))
        left,right = sum(portfolio[:4:2]),sum(portfolio[4::2])
        agreed = np.where(left*right>0,np.sign(left)*np.minimum(abs(left),abs(right)),0.)
        amount = np.stack([*portfolio,agreed],axis=2)
        q = tower.physical(p[a:b].astype(float),code)
        out[a:b] = np.exp(q[...,2,None]*code[0]/code[6])*np.expm1(amount*code[0]/code[6])*code[6]/code[0]
    return out


def weights(history,k):
    cols = [np.arange(0,D-1,2),np.arange(1,D-1,2),np.array([D-1])]
    w = np.zeros((3,D))
    for j,ix in enumerate(cols):
        w[j,ix] = (.12,.08,.35)[j]
    return stages.regularize(history,0,w,cols)


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    stages.early.run_rolling(sys.modules[__name__])


def predict(streams,w):
    p = streams[-1].copy()
    p[...,2:] += (design(streams)@w).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
