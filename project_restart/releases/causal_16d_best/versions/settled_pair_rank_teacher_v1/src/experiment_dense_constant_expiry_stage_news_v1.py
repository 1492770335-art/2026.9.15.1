"""Compare stage revisions referring to exactly the same future time interval at two issue times."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_name_specific_stage_horizons_v1 as parent

ref,prior,tower,rel,onset,stages = parent.ref,parent.prior,parent.tower,parent.rel,parent.onset,parent.stages
TARGETS = (2,)
ARMS = ('near_repricing','deferred_repricing','still_outstanding')
OUT = ref.OUT.parent/'dense_constant_expiry_stage_news_v1'
STAGES = (*parent.peer.STAGES,'constant_expiry_stage_news')
D = 12
stage_streams = parent.stage_streams


def interval(start,end):
    knots = (0,5,20,60)
    return np.array([np.interp(end,knots,v)-np.interp(start,knots,v) for v in np.eye(4)[1:]])


def components(change):
    t = np.arange(len(change))
    near,late,still = np.zeros((*change.shape[:2],3)).transpose(2,0,1)
    for age in (5,20):
        old = change[(t-age).clip(0)]
        for start,end,output in ((0,20,near),(20,40,late)):
            recent = change@interval(start,end)
            earlier = old@interval(start+age,end+age)
            ok = (t>=age)[:,None]
            output += .5*ok*(recent-earlier)
            if start==0:
                still += .5*ok*np.where(recent*earlier>0,np.sign(recent)*np.minimum(abs(recent),abs(earlier)),0.)
    return near,late,still


def design(streams):
    grid,*sources,p = streams
    code = tower.curve.codec()
    out = np.empty((*p.shape[:2],D))
    for a,b in rel.fields.parent.sessions(grid):
        q = tower.physical(p[a:b].astype(float),code)
        for j,(old,new) in enumerate(zip(sources,sources[1:])):
            change = tower.physical(new[a:b].astype(float),code)-tower.physical(old[a:b].astype(float),code)
            change -= change.mean(1,keepdims=True)
            own = change[...,2]
            for k,v in enumerate(components(change)):
                adj = v-own*(own*v).sum(1,keepdims=True)/((own**2).sum(1,keepdims=True)+1e-8)
                out[a:b,:,3*j+k] = np.exp(q[...,2]*code[0]/code[6])*np.expm1(adj*code[0]/code[6])*code[6]/code[0]
    return out


def weights(history,k):
    cols = [np.arange(j,D,3) for j in range(3)]
    w = np.zeros((3,D))
    for j,col in enumerate(cols):
        w[j,col] = .1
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
