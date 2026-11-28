"""Fit a temporal multi-task model to two later mark innovations and the remaining long-horizon residual."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
from functools import lru_cache
import json
import sys
import numpy as np
import torch
from torch import nn

import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_deferred_mark_regression_v1 as base

ref,tower,onset,rel,stages=base.ref,base.tower,base.onset,base.rel,base.stages
stage_streams=base.stage_streams
TARGETS=(2,)
ARMS=('late_marks','full_residual','full_residual_orthogonal')
D=3
OUT=ref.OUT.parent/'dense_deferred_mark_gru_v1'
STAGES=(*ref.model.STAGES,'deferred_mark_gru')
LOOKBACK=8


class MarkNet(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.encode=nn.Linear(width,24)
        self.memory=nn.GRU(24,24,batch_first=True)
        self.readout=nn.Sequential(nn.Linear(72,24),nn.SiLU(),nn.Linear(24,3))

    def forward(self,x):
        n,steps,names,_=x.shape
        local=self.encode(x).tanh().transpose(1,2)
        seq=local.reshape(n*names,steps,24).contiguous()
        _,last=self.memory(seq)
        state=last.reshape(n,names,24)
        pooled=state.mean(1,keepdim=True)
        z=self.readout(torch.cat((state,local[:,:,-1],state*pooled),dim=2))
        return z-z.mean(1,keepdim=True)


def chunks(streams):
    raw,grid,_,p=streams
    code=tower.curve.codec()
    for a,b,m,ok in tower.src.event.sessions(raw,grid):
        q=tower.physical(p[a:b].astype(float),code)
        cash=m.cumsum(0)
        gap=np.vstack((np.zeros(50,int),(~ok).cumsum(0)))
        x=base.features(q,raw[a:b],cash).astype(np.float32)
        yield a,b,x,q,cash,gap


@lru_cache(maxsize=12)
def samples(day):
    rows=[]
    for a,b,x,q,cash,gap in chunks(stage_streams(day,'rolling')):
        source=np.arange(day%5,len(q),5)
        t=source[source+60<len(q)]
        valid=gap[t+61]==gap[t]
        target=base.realized(q,cash,t)
        target-=(target*valid[...,None]).sum(1,keepdims=True)/valid.sum(1,keepdims=True)[...,None].clip(1)
        ind=(np.arange(len(t))[:,None]-np.arange(LOOKBACK-1,-1,-1)).clip(0)
        # Do not train on padded windows. Each saved observation maps back to its original session.
        use=(valid.sum(1)>=25)&(np.arange(len(t))>=LOOKBACK-1)
        rows.append((x[source],ind[use],target[use].astype(np.float32),valid[use]))
    return rows


def device():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def train_net(end):
    torch.manual_seed(14651)
    dev=device()
    banks,indices,targets,masks=[],[],[],[]
    offset=0
    for d in range(4,end):
        for x,i,y,mask in samples(d):
            banks.append(x)
            indices.append(i+offset)
            targets.append(y)
            masks.append(mask)
            offset+=len(x)
    x,ind,y,mask=[torch.as_tensor(np.concatenate(z),device=dev) for z in (banks,indices,targets,masks)]
    scale=((y.square()*mask[...,None]).sum((0,1))/mask.sum()).sqrt().clamp_min(.01)
    net=MarkNet(x.shape[-1]).to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.0012,weight_decay=.05)
    for _ in range(3):
        for ids in torch.randperm(len(ind),device=dev).split(64):
            v=net(x[ind[ids]])
            resid=(v-(y[ids]/scale).clamp(-6,6))*mask[ids,:,None]
            full=(resid*scale).sum(-1)/scale.square().sum().sqrt()
            loss=(resid.square().sum()*.33+.65*full.square().sum())/mask[ids].sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),1.)
            opt.step()
    torch.save(dict(width=x.shape[-1],state=net.cpu().state_dict(),scale=scale.cpu()),OUT/f'gru_{end}.pt')
    print('trained through day',end,'windows',len(ind),'device',dev,flush=True)


@torch.inference_mode()
def design(streams,diagnose=False):
    raw,grid,end,p=streams
    dev=device()
    saved=torch.load(OUT/f'gru_{end}.pt',map_location='cpu',weights_only=True)
    net=MarkNet(saved['width']).to(dev).eval()
    net.load_state_dict(saved['state'])
    scale=saved['scale'].to(dev)
    out=np.zeros((*p.shape[:2],D))
    skill=np.zeros((5,5))
    for a,b,x,q,cash,gap in chunks(streams):
        xt=torch.as_tensor(x,device=dev)
        values=[]
        for t in range(0,len(x),64):
            now=np.arange(t,min(t+64,len(x)))[:,None]
            hist=(now-5*np.arange(LOOKBACK-1,-1,-1)).clip(0)
            values.append((net(xt[hist])*scale).cpu().numpy().astype(float))
        v=np.concatenate(values)
        marks=v[...,:2].sum(2)
        full=v.sum(2)
        curves=q-q.mean(1,keepdims=True)
        ct=curves.transpose(0,2,1)
        hedge=np.linalg.solve(ct@curves+.005*np.eye(3),ct@full[...,None])
        out[a:b]=np.stack((marks,full,full-(curves@hedge)[...,0]),axis=2)
        if diagnose:
            t=np.arange(35,len(q)-60,5)
            good=gap[t+61]==gap[t]
            good&=(good.sum(1,keepdims=True)>=25)
            target=base.realized(q,cash,t)
            vec=np.stack((marks[t],full[t],target[...,:2].sum(2),target.sum(2)),axis=2)
            vec-=(vec*good[...,None]).sum(1,keepdims=True)/good.sum(1,keepdims=True)[...,None].clip(1)
            z=vec[good]
            obs=np.column_stack((np.ones(len(z)),z))
            skill+=obs.T@obs
    return (out,skill) if diagnose else out


def moments(day):
    streams=stage_streams(day,'rolling')
    x,g=design(streams,True)
    np.save(OUT/f'skill_day_{day}.npy',g)
    y=onset.settled.load(day,'y')[...,2]
    v=np.column_stack((np.ones(y.size),streams[-1][...,2].ravel(),y.ravel(),x.reshape(-1,D)))
    return (v.T@v)[None]


weights=base.weights


def fit_selected(history,selected):
    return stages.selected_weights(sys.modules[__name__],history,selected)


def train_rolling():
    OUT.mkdir(exist_ok=True)
    samples.cache_clear()
    for end in (6,8,12):
        train_net(end)
    stages.early.run_rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        train_net(16)
    reports=[]
    for start in (8,12):
        g=sum(np.load(OUT/f'skill_day_{d}.npy') for d in range(start,start+4))
        c=g[1:,1:]-np.outer(g[0,1:],g[0,1:])/g[0,0]
        r=c/np.sqrt(np.outer(c.diagonal(),c.diagonal())).clip(1e-10)
        reports.append(dict(days=[start+1,start+4],joint_marks=r[0,2],full_residual=r[1,3]))
    (OUT/'component_skill.json').write_text(json.dumps(reports,indent=2))
    print(reports,flush=True)


def predict(streams,w):
    p=streams[-1].copy()
    p[...,2]+=(design(streams)@w[:,0]).astype(p.dtype)
    return p


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
