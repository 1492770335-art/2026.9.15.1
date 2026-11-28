"""Gate two forecasts for the same future interval by the error of their already expired portion."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_constant_expiry_stage_news_v1 as prior
import prepare_dense_constant_expiry_stage_news_reference_v1 as ref

tower,rel,onset,stages = prior.tower,prior.rel,prior.onset,prior.stages
TARGETS = (2,)
ARMS = ('expired_slice_per_name','cross_stock_skill','persistent_observed_skill')
OUT = ref.OUT.parent/'dense_paid_expiry_stage_news_v1'
STAGES = (*prior.STAGES,'paid_expiry_stage_news')
D = 12
weights = prior.weights


def stage_streams(day,kind):
    streams = stages.streams_with_grid(day,kind,prior.prior.SOURCES,ref.OUT)
    return [onset.settled.load(day,'x')[:len(streams[0])],*streams]


def paid_signals(old,new,path,ok):
    n = len(old)
    gaps = np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
    change = new-old
    change -= change.mean(1,keepdims=True)
    out = np.zeros((n,50,3))
    t = np.arange(n)
    for index,age in enumerate((5,20)):
        s = (t-age).clip(0)
        good = (t>=age)[:,None]&(gaps[t+1]==gaps[s])
        y = path-path[s]
        error = y-.5*(old[s,:,index]+new[s,:,index])
        error -= (good*error).sum(1,keepdims=True)/good.sum(1,keepdims=True).clip(1)
        expired = change[s,:,index]
        e_unit = np.sqrt(stages.moving((error**2*good).mean(1),60))+.02
        u_unit = np.sqrt((expired**2).mean(1))+.0002
        observation = (expired/(u_unit[:,None]))*(error/e_unit[:,None])*good
        local = np.tanh(observation)
        breadth = (observation.sum(1,keepdims=True)-observation)/(good.sum(1,keepdims=True)-good).clip(1)
        pooled = np.tanh(2*breadth)
        memory = np.tanh(2*stages.moving(local,120))
        before = change[s]@prior.interval(age,age+20)
        recent = change[...,1]
        still = np.where(before*recent>0,np.sign(recent)*np.minimum(abs(before),abs(recent)),0.)*good
        far = change[...,2]
        still -= far*(far*still).sum(1,keepdims=True)/((far**2).sum(1,keepdims=True)+1e-8)
        for j,g in enumerate((local,pooled,memory)):
            z = still*g
            out[:,:,j] += .5*(z-z.mean(1,keepdims=True))
    return out


def design(streams):
    raw,grid,*sources,p = streams
    code = tower.curve.codec()
    out = np.zeros((*p.shape[:2],D))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        path = m.cumsum(0)
        q = tower.physical(p[a:b].astype(float),code)
        for j,(left,right) in enumerate(zip(sources,sources[1:])):
            old,new = [tower.physical(v[a:b].astype(float),code) for v in (left,right)]
            amt = paid_signals(old,new,path,ok)
            out[a:b,:,3*j:3*j+3] = np.exp(q[...,2,None]*code[0]/code[6])*np.expm1(amt*code[0]/code[6])*code[6]/code[0]
    return out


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
