"""Learn persistent and surprising coordinates from all anonymous features before supervised scoring."""
import sys
from functools import lru_cache
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_realized_factor_surprises_v1 as factor

ref,tower,rel,onset,strip = factor.ref,factor.tower,factor.rel,factor.onset,factor.strip
read_p,REFERENCE = factor.read_p,factor.REFERENCE
OUT = REFERENCE.parent/'dense_time_lagged_book_coordinates_v1'
TARGETS = (0,1,2)
ARMS = ('unexpected_feature_values','expected_feature_values','state_dependent_surprise')
LAGS = (5,20,60)
K = 8
N = len(LAGS)*K


def state(x,center,scale):
    return np.tanh((np.arcsinh(x.astype(np.float32))-center)/scale)


def whiten(cov):
    eig,v = np.linalg.eigh(cov)
    return v/(np.sqrt(eig.clip(0)+.015))


@lru_cache(maxsize=1)
def coordinates():
    rows = [np.arcsinh(onset.settled.load(day,'x')[day%17::17].astype(np.float32)) for day in range(4)]
    data = np.concatenate(rows)
    center = data.mean(0)
    scale = np.sqrt(np.mean((data-center)**2,axis=(0,1))).clip(.015)
    del rows,data
    fit = np.zeros((len(LAGS),200,200))
    for day in range(4):
        raw,grid = [onset.settled.load(day,k) for k in ('x','time')]
        for a,b in rel.fields.parent.sessions(grid):
            t = np.arange(a+day%17,b-60,17)
            if not len(t):
                continue
            now = state(raw[t],center,scale).reshape(-1,100).astype(float)
            for j,h in enumerate(LAGS):
                later = state(raw[t+h],center,scale).reshape(-1,100)
                x = np.column_stack((now,later))
                x -= x.mean(0)
                fit[j] += x.T@x/len(x)
    bank = []
    for mat in fit/8:
        left,right = whiten(mat[:100,:100]),whiten(mat[100:,100:])
        u,s,v = np.linalg.svd(left.T@mat[:100,100:]@right,full_matrices=False)
        bank.append(np.stack(((left@u[:,:K])*s[:K],right@v[:K].T)))
    return center,scale,np.stack(bank)


def blocks(raw,grid,p,stride=1,offset=0):
    center,scale,bank = coordinates()
    for a,b in rel.fields.parent.sessions(grid):
        times = np.arange(a+offset,b,stride)
        for lo in range(0,len(times),180):
            t = times[lo:lo+180]
            vals = state(raw[t],center,scale).astype(float)
            news,expected = [],[]
            for h,(left,right) in zip(LAGS,bank):
                past = state(raw[np.maximum(t-h,a)],center,scale).astype(float)@left
                now = vals@right
                news.append(now-past)
                expected.append(past)
            later,earlier = np.concatenate(news,axis=2),np.concatenate(expected,axis=2)
            yield t,np.concatenate((p[t],later,earlier,later*np.tanh(earlier)),axis=2)


@lru_cache(maxsize=12)
def record(day):
    return score_record(day,blocks)


def score_record(day,build):
    p = read_p(day)
    raw,grid,y = [onset.settled.load(day,k) for k in ('x','time','y')]
    pred = p.reshape(-1,3).astype(float)
    truth = y.reshape(-1,3).astype(float)
    pred -= pred.mean(0)
    slope = ((pred*(truth-truth.mean(0))).mean(0)/(pred**2).mean(0)).clip(.25,3)
    size = 6+3*N
    g = np.zeros((2,size,size))
    for t,x in build(raw,grid,p,9,day%9):
        v = np.concatenate((x,y[t]/slope-p[t]),axis=2)
        avg = v.mean(1)
        rr = (v-avg[:,None]).reshape(-1,size)
        g[0] += rr.T@rr/50
        g[1] += avg.T@avg
    return g/(len(p)/9)


def train(end):
    rows = np.stack([record(d) for d in range(4,end)])
    return fit_rows(rows)


def fit_rows(rows):
    coeff = np.zeros((2,3,3+3*N,3))
    for mode in range(2):
        g = rows[:,mode].mean(0)
        for j in range(3):
            ix = np.arange(3+j*N,3+(j+1)*N)
            proj = np.eye(len(g)-3)[:,ix]
            cov = g[:3,:3]
            proj[:3] = -np.linalg.solve(cov+.05*np.diag(cov.diagonal().clip(1e-7)),g[:3,ix])
            risk = proj.T@g[:-3,:-3]@proj
            sd = risk.diagonal().clip(1e-9)**.5
            eig,v = np.linalg.eigh(risk/np.outer(sd,sd))
            basis = proj@(v/(sd[:,None]*np.sqrt(3+eig.clip(0))))
            gain = basis.T@rows[:,mode,:-3,-3:]
            mu = gain.mean(0)
            coeff[mode,j] = basis@(mu**3/(mu**2+3*gain.var(0)/len(rows)+1e-10))
    return coeff


def signals(raw,grid,p,bank,build=blocks):
    out = np.empty((*p.shape[:2],3,3))
    for t,x in build(raw,grid,p):
        avg = x.mean(1,keepdims=True)
        for j in range(3):
            out[t,:,j] = (x-avg)@bank[0,j]+avg@bank[1,j]
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
