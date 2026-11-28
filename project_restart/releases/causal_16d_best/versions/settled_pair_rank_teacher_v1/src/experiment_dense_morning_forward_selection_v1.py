"""Validate morning router and readout adaptations on later, disjoint parts of the same morning."""
import sys
import experiment_dense_market_conditional_graph_risk_v1
import numpy as np
import torch
import experiment_dense_morning_quote_readout_v1 as readout

morning,online,peers = readout.morning,readout.online,readout.peers
ref,tower,rel,onset,stages = morning.ref,morning.tower,morning.rel,morning.onset,morning.stages
TARGETS = (2,)
ARMS = ('forward_validated_update','previous_block_experts','confirmed_network_updates')
OUT = morning.OUT.parent/'dense_morning_forward_selection_v1'
STAGES = (*morning.STAGES,'purged_morning_validation')
D = 3


def both(net,h,logits,z,common,vol,mix):
    parts = [fn(net,h,logits,z,common,vol,mix) for fn in (morning.router.derivatives, readout.features)]
    return torch.cat(parts,dim=2)


def stage_streams(day,kind):
    _,p = stages.streams_with_grid(day,kind,(),ref.OUT)
    raw = onset.settled.load(day,'x')[:len(p)]
    grid = onset.settled.load(day,'time')[:len(p)]
    peers.source.network(4)
    return [raw,grid,peers.decompose(raw,4,both),p]


def validation_price(gram):
    n = gram[0,0]
    cov = gram[1:,1:]/n-np.outer(gram[0,1:],gram[0,1:])/n**2
    slope = np.clip(cov[0,1]/max(cov[0,0],1e-6),.25,3)
    return cov[2:,1]/slope-cov[2:,0],cov[2:,2:]


def confidence(trials):
    # Each utility is measured on a later block whose realized returns never overlap the fit.
    pay,risk = np.mean(trials,axis=0)
    return np.clip(pay/(risk+.0001),0.,1.)


def afternoon_weights(grams):
    grams = [g for g in grams if g[0,0]>=350]
    if len(grams)<2:
        return np.zeros((36,2))
    prices = [validation_price(g) for g in grams]
    def utility(w,k):
        rhs,cov = prices[k]
        return w@rhs,w@cov@w
    trials = []
    experts = []
    for k in range(1,len(grams)):
        w = online.solve(sum(grams[:k]))
        trials.append(utility(w,k))
        individual = online.solve(grams[k-1])
        credibility = confidence([utility(individual,t) for t in range(k,len(grams))])
        experts.append(individual*credibility)
    return np.column_stack((online.solve(sum(grams))*confidence(trials),np.mean(experts,axis=0)))


def design(streams):
    raw,grid,encoded,p = streams
    out = np.zeros((*p.shape[:2],D))
    after = grid>=2401
    if not after.any():
        return out
    left,right = np.split(encoded,2,axis=2)
    views = (left-left.mean(1,keepdims=True,dtype=float),readout.neutral.neutral(right,p))
    grams = np.zeros((2,4,39,39))
    code = tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        path = m.cumsum(0)
        gaps = np.vstack((np.zeros(50),(~ok).cumsum(0)))
        for k in range(4):
            ix = np.flatnonzero((grid[a:b]>=1+600*k)&(grid[a:b]<601+600*k))[:-60]
            if not len(ix):
                continue
            good = gaps[ix+61]==gaps[ix]
            cash = path[ix+60]-path[ix]
            target = code[3]+code[6]*np.expm1(code[0]*cash/code[6])/code[0]
            if good.any():
                for j,v in enumerate(views):
                    grams[j,k] += morning.audit.gram(target[good],p[a+ix,:,2][good],v[a+ix][good])
    predictions = [v[after]@afternoon_weights(g) for v,g in zip(views,grams)]
    out[after,:,:2] = .5*(predictions[0]+predictions[1])
    shared = peers.vintage.shared(predictions[0][...,0],predictions[1][...,0])
    out[after,:,2] = shared-shared.mean(1,keepdims=True)
    return out


def weights(history,k):
    return .5*np.eye(D)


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
