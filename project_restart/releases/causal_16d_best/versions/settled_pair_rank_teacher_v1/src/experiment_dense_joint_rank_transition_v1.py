"""Project settlements through a joint distribution of the short, medium, and distal rank bands."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_origin_rank_installments_reference_v1 as ref

tower,rel,onset,stages=ref.model.tower,ref.model.rel,ref.model.onset,ref.model.stages
soft=ref.model.soft
TARGETS=(2,)
ARMS=('short_medium_destination','joint_destination','conditional_third_rank')
D=6
OUT=ref.OUT.parent/'dense_joint_rank_transition_v1'
STAGES=(*ref.model.STAGES,'joint_rank_transition')


def stage_streams(day,kind):
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return [onset.settled.load(day,k)[:len(p)] for k in ('x','time')]+[p]


def conditional_rates(stats):
    def estimate(values,prior):
        return (values[...,0]+40*prior)/(values[...,1]+40)
    # Shrink the three-way fit towards the lower-order marginals using observed cell support.
    long=estimate(stats.sum((0,1)),0.)
    first=estimate(stats.sum(1),long)[...,None,:]
    second=estimate(stats.sum(0),long)[None,:,:]
    lower=first+second-long
    joint=estimate(stats,lower)
    near=estimate(stats.sum(2),0.)
    return np.stack((np.broadcast_to(near[...,None],joint.shape),joint,joint-lower)).reshape(3,64)


def design(streams):
    raw,grid,p=streams
    code=tower.curve.codec()
    out=np.zeros((*p.shape[:2],D))
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        groups=soft.memberships(q)
        pairs=groups.reshape(len(q),50,2,4,4)
        marg=pairs.sum(-1)
        # short × (medium, distal), preserving each state's soft membership mass.
        triple=(marg[:,:,0,:,None,None]*pairs[:,:,1,None,:,:]).reshape(len(q),50,64)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        transition=np.zeros((2,2,16,64))
        stats=np.zeros((64,2))
        for t in range(0,len(m),5):
            transition*=np.exp(-5/600.)
            stats*=np.exp(-5/600.)
            s=t-15
            if s>=0:
                valid=gap[t+1]==gap[s]
                if valid.sum()>=25:
                    change=cash[t]-cash[s]+q[t,:,0]-q[s,:,1]
                    err=(change[valid]-change[valid].mean()).clip(-3,3)
                    g=triple[s,valid]
                    stats[:,0]+=g.T@err
                    stats[:,1]+=g.sum(0)
            for leg,h in enumerate((20,40)):
                if t>=h:
                    good=gap[t+1]==gap[t-h]
                    transition[leg]+=groups[t-h,good].transpose(1,2,0)@triple[t,good]
            marginal=transition.sum(2,keepdims=True)+.25
            counts=transition+32*marginal/marginal.sum(-1,keepdims=True)
            prob=counts/counts.sum(-1,keepdims=True)
            values=conditional_rates(stats.reshape(4,4,4,2))
            projected=prob.sum(0)@values.T
            z=np.einsum('tsji,jim->tsmj',groups[t:t+5],projected)
            out[a+t:min(a+t+5,b)]=(z-z.mean(1,keepdims=True)).reshape(len(z),50,D)
    return out


def moments(day):
    return stages.stage_moments(sys.modules[__name__],day)


def weights(history,k):
    return stages.regularize(history,0,np.zeros((3,D)),np.arange(D).reshape(3,2))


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
