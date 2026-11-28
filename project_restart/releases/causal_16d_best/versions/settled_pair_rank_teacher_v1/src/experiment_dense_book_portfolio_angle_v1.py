"""Retain the existing fast-book direction and bound the angle of each update using observable forecast risk."""
import sys
import numpy as np
import torch

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_separated_book_speeds_v1 as prior

parent = prior.parent
ref,tower,rel,onset,strip = parent.ref,parent.tower,parent.rel,parent.onset,parent.strip
read_p,REFERENCE,TARGETS = parent.read_p,parent.REFERENCE,parent.TARGETS
OUT = REFERENCE.parent/'dense_book_portfolio_angle_v1'
ARMS = ('relative_rotation','market_rotation','combined_rotation')


def train(end):
    return prior.train(end)[:,:103,:,0]


def causal_moment(x):
    return parent.moving(x,120)


def rotations(q,z):
    common = q.mean(1)
    zm = z.mean(1)
    deviation = common-causal_moment(common)
    news = zm-causal_moment(zm)
    vp = causal_moment(deviation**2)
    cov = causal_moment(deviation*news)
    market = news-deviation*cov/(vp+.002)
    # Risk includes 120 observations of memory, with a small floor during the opening.
    rad = .035*np.sqrt(vp+.002)
    market = market*rad/np.sqrt(causal_moment(market**2)+rad**2)
    qp = q-common[:,None]
    relative = z-zm[:,None]
    var = np.mean(qp**2,axis=1,keepdims=True)
    relative -= qp*(qp*relative).mean(1,keepdims=True)/(var+1e-9)
    # Remove the component parallel to the incumbent 50-stock vector before limiting rotation.
    rad = .035*np.sqrt(var+.002)
    relative *= rad/np.sqrt((relative**2).mean(1,keepdims=True)+rad**2)
    return relative,market[:,None]


def signals(raw,grid,p,bank):
    out = np.zeros((*p.shape[:2],len(ARMS),len(TARGETS)))
    for a,b,x in parent.features(raw,grid,p):
        for k,target in enumerate(TARGETS):
            z = x[:,:103]@bank[k]
            relative,market = rotations(p[a:b,:,target].astype(float),z)
            out[a:b,:,0,k] = relative
            out[a:b,:,1,k] = market
            out[a:b,:,2,k] = relative+market
    return out


def predict(raw,grid,p,params):
    return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)


if __name__=='__main__':
    torch.set_num_threads(2)
    strip.evaluation.rolling(sys.modules[__name__])
