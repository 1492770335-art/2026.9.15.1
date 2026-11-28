"""Calibrate the current-frame component of the frozen mark GRU separately from its explicit trajectory."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import prepare_dense_deferred_mark_gru_reference_v1 as ref

model=ref.model
tower,rel,onset,stages=model.tower,model.rel,model.onset,model.stages
TARGETS=(2,)
ARMS=('static_and_history','directions_outside_incumbent','shared_and_disagreeing')
D=6
OUT=ref.OUT.parent/'dense_deferred_gru_static_history_v1'
STAGES=(*model.STAGES,'deferred_gru_static_history')


def stage_streams(day,kind):
    streams=model.stage_streams(day,kind)
    p=ref.read_p(day) if kind=='rolling' else np.load(ref.OUT/f'{kind}_{day}.npy')
    return (*streams,p)


@torch.inference_mode()
def design(streams):
    *source,p=streams
    end=source[-2]
    dev=model.device()
    saved=torch.load(model.OUT/f'gru_{end}.pt',map_location='cpu',weights_only=True)
    net=model.MarkNet(saved['width']).to(dev).eval()
    net.load_state_dict(saved['state'])
    scale=saved['scale'].to(dev)
    out=np.zeros((*p.shape[:2],D))
    for a,b,x,q,cash,gap in model.chunks(source):
        xt=torch.as_tensor(x,device=dev)
        for t in range(0,len(x),64):
            now=np.arange(t,min(t+64,len(x)))[:,None]
            hist=(now-5*np.arange(model.LOOKBACK-1,-1,-1)).clip(0)
            def mark(inp):
                return (net(inp)*scale)[...,:2].cpu().numpy().astype(float).sum(2)
            full=mark(xt[hist])
            frame=mark(xt[now].expand(-1,model.LOOKBACK,-1,-1))
            history=full-frame
            sl=slice(a+t,a+t+len(now))
            own=p[sl,:,2].astype(float)
            own-=own.mean(1,keepdims=True)
            z=np.stack((frame,history),axis=2)
            hedge=(own[...,None]*z).sum(1,keepdims=True)/((own**2).sum(1)[:,None,None]+1e-8)
            relative=z-own[...,None]*hedge
            common=np.sign(frame)*np.minimum(abs(frame),abs(full))*(frame*full>0)
            common-=common.mean(1,keepdims=True)
            out[sl]=np.concatenate((z,relative,common[...,None],(frame-common)[...,None]),axis=2)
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
