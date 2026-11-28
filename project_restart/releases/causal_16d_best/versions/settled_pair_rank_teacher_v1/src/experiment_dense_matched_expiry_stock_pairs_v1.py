"""Correct relative prices by comparing names with similar current curves but different outstanding stage news."""
import sys
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_expiry_panel_consensus_v1 as pool

prior,ref,tower,rel,onset,stages = pool.prior,pool.ref,pool.tower,pool.rel,pool.onset,pool.stages
TARGETS = (2,)
ARMS = ('near_ties_at_sixty','near_ties_across_curve','unpriced_peer_component')
OUT = ref.OUT.parent/'dense_matched_expiry_stock_pairs_v1'
STAGES = (*prior.STAGES,'matched_expiry_stock_pairs')
D = 12
stage_streams,weights = pool.stage_streams,pool.weights


def compare(q,z):
    norm = q-q.mean(1,keepdims=True)
    norm /= np.sqrt((norm**2).mean(1,keepdims=True))+.03
    parts = []
    for dims in ([2],[0,1,2]):
        values = norm[:,:,dims]
        sq = (values**2).sum(2)
        dist = (sq[:,:,None]+sq[:,None,:]-2*values@values.transpose(0,2,1)).clip(0)
        pair = np.exp(-dist/(.18*len(dims)))
        pair[:,np.arange(50),np.arange(50)] = 0
        mass = pair.sum(2)
        # Symmetric normalization prices both legs of each comparison with equal and opposite weights.
        pair /= 2+np.maximum(mass[:,:,None],mass[:,None,:])
        total = pair.sum(2)[...,None]*z-pair@z
        parts.append(total)
    peer = z-parts[1]
    unique = peer-z*(z*peer).sum(1,keepdims=True)/((z**2).sum(1,keepdims=True)+1e-9)
    return parts[0],parts[1],unique


def design(streams):
    grid,*sources,p = streams
    code = tower.curve.codec()
    out = np.empty((*p.shape[:2],D))
    for a,b in rel.fields.parent.sessions(grid):
        q = tower.physical(p[a:b].astype(float),code)
        source = []
        for old,new in zip(sources,sources[1:]):
            dx = tower.physical(new[a:b].astype(float),code)-tower.physical(old[a:b].astype(float),code)
            dx -= dx.mean(1,keepdims=True)
            z = prior.components(dx)[2]
            z -= dx[...,2]*(z*dx[...,2]).sum(1,keepdims=True)/((dx[...,2]**2).sum(1,keepdims=True)+1e-8)
            source.append(z-z.mean(1,keepdims=True))
        tape = np.stack(source,axis=2)
        for lo in range(0,len(q),100):
            sl = slice(lo,min(lo+100,len(q)))
            signals = np.stack(compare(q[sl],tape[sl]),axis=3).reshape(len(q[sl]),50,D)
            out[a+sl.start:a+sl.stop] = np.exp(q[sl,:,2,None]*code[0]/code[6])*np.expm1(signals*code[0]/code[6])*code[6]/code[0]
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
