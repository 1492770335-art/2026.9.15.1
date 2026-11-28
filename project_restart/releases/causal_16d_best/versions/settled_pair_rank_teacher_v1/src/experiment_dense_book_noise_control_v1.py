"""Use future unpredictable book changes as training-only control variates for noisy returns."""
import sys
from functools import lru_cache
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_cross_feature_innovations_v1 as upstream
import prepare_dense_short_news_cash_transfer_reference_v1 as ref

tower,rel,onset,strip = upstream.tower,upstream.rel,upstream.onset,upstream.strip
REFERENCE = ref.OUT
OUT = REFERENCE.parent/'dense_book_noise_control_v1'
TARGETS = (0,1,2)
ARMS = ('ordinary_readout','noise_adjusted_target','replicated_noise_adjustment')
K = upstream.K
WIDTH = 3+4*K


def read_p(day):
    p = ref.read_p(day)
    if 8<=day<16:
        p = p.copy()
        p[...,0] += tower.src.prior.base.ref.short_market_changes()[day][:,None]
    return p


def design(raw,grid,p,day=None):
    center,scale,bank = upstream.coordinates()
    for a,b in rel.fields.parent.sessions(grid):
        times = np.arange(a,b) if day is None else np.arange(a+40+day%9,b-20,9)
        for first in range(0,len(times),180):
            t = times[first:first+180]
            now = upstream.features.state(raw[t],center,scale).astype(float)
            pred,prev,unknown = [],[],[]
            for lag,(w,v,ar) in zip(upstream.LAGS[:2],bank[:2]):
                old,older = [upstream.features.state(raw[np.maximum(t-k,a)],center,scale).astype(float) for k in (lag,2*lag)]
                fitted = now@w[:100]+(now-old)@w[100:]
                total = w+ar
                issued = old@total[:100]+(old-older)@total[100:]
                pred.append(fitted)
                prev.append((now-old)@v-issued)
                if day is not None:
                    later = upstream.features.state(raw[t+lag],center,scale).astype(float)
                    unknown.append((later-now)@v-now@ar[:100]-(now-old)@ar[100:]-fitted)
            yield t,np.concatenate((p[t],*pred,*prev,*unknown),axis=2)


@lru_cache(maxsize=12)
def record(day):
    raw,grid,y = [onset.settled.load(day,k) for k in ('x','time','y')]
    p = read_p(day)
    q = p.reshape(-1,3).astype(float)
    truth = y.reshape(-1,3).astype(float)
    q -= q.mean(0)
    slope = ((q*(truth-truth.mean(0))).mean(0)/(q*q).mean(0)).clip(.25,3)
    n = WIDTH+2*K+3
    gram = np.zeros((2,n,n))
    count = 0
    for t,x in design(raw,grid,p,day):
        row = np.concatenate((x,y[t]/slope-p[t]),axis=2)
        avg = row.mean(1)
        rr = (row-avg[:,None]).reshape(-1,n)
        gram[0] += rr.T@rr/50
        gram[1] += avg.T@avg
        count += len(t)
    return gram/count


def solve(cov,xy,ridge):
    return np.linalg.solve(cov+ridge*np.diag(cov.diagonal().clip(1e-8)),xy)


def fit(a,b):
    g = a.mean(0)
    # Estimate the unpredictable component on other dates than those used to fit the live readout.
    cols = np.arange(WIDTH,WIDTH+2*K)
    remove = np.eye(len(g))[:,cols]
    remove[:WIDTH] = -solve(g[:WIDTH,:WIDTH],g[:WIDTH,cols],.25)
    teacher = np.zeros((len(g),3))
    for k in range(3):
        mask = np.arange(K if k==0 else 2*K)
        R = remove[:,mask]
        teacher[:,k] = R@solve(R.T@g@R,R.T@g[:,-3+k],1.)
    g2 = b.mean(0)
    x = np.eye(len(g))[:,3:WIDTH]
    x[:3] = -solve(g2[:3,:3],g2[:3,3:WIDTH],.08)
    cov = x.T@g2@x
    sd = cov.diagonal().clip(1e-9)**.5
    eig,v = np.linalg.eigh(cov/np.outer(sd,sd))
    basis = x@(v/(sd[:,None]*np.sqrt(eig.clip(0)+3)))
    gains = []
    for target in (np.eye(len(g))[:,-3:],np.eye(len(g))[:,-3:]-teacher):
        pay = basis.T@b@target
        mu = pay.mean(0)
        gains.append(basis[:WIDTH]@(mu**3/(mu**2+3*pay.var(0)/len(b)+1e-9)))
    return np.stack(gains)


def train(end):
    rows = np.stack([record(d) for d in range(4,end)])
    return np.stack([[fit(rows[i::2,j],rows[1-i::2,j]) for j in (0,1)] for i in (0,1)])


def signals(raw,grid,p,bank):
    out = np.zeros((*p.shape[:2],3,3))
    for t,x in design(raw,grid,p):
        avg = x.mean(1,keepdims=True)
        group = []
        for co in bank:
            group.append(np.stack([(x-avg)@co[0,i]+avg@co[1,i] for i in (0,1)],axis=2))
        out[t,:,:2] = (group[0]+group[1])*.5
        a,b = [v[:,:,1] for v in group]
        out[t,:,2] = np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
