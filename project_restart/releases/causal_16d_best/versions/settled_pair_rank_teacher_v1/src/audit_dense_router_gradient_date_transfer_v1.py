"""Test whether the morning's attention update transfers to the same or a different afternoon."""
import json
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_crossday_router_derivatives_v1 as model


def gram(y,p,z):
    x = np.column_stack((np.ones(p.size),p.ravel(),y.ravel(),z.reshape(p.size,-1)))
    return x.T@x


def corr(g,w):
    n = g[0,0]
    cov = g[1:,1:]/n-np.outer(g[0,1:],g[0,1:])/n**2
    delta = np.r_[1.,0.,w]
    return (delta@cov[:,1])/np.sqrt((delta@cov@delta)*cov[1,1])


def fit(g):
    n = g[0,0]
    cov = g[1:,1:]/n-np.outer(g[0,1:],g[0,1:])/n**2
    rhs = cov[2:,1]/(cov[0,1]/cov[0,0])-cov[2:,0]
    risk = cov[2:,2:]
    return np.linalg.solve(risk+4*np.diag(risk.diagonal().clip(1e-9)),rhs).clip(-.8,.8)


def check_derivatives(day):
    raw = model.onset.settled.load(day,'x')[:83]
    model.peers.source.network(4)
    direction = np.random.default_rng(3391).normal(size=model.CHANNELS)*.35
    def compare(net,h,logits,z,common,vol,mix):
        g = model.derivatives(net,h,logits,z,common,vol,mix)
        d = torch.as_tensor(direction,device=z.device,dtype=z.dtype)
        approx = g@d
        odd,even = h[:,:,0]-h[:,:,1],h.mean(2)
        bump = ((net.oq(odd)*d[18:])@net.ok(odd).transpose(1,2)
                +(net.eq(even)*d[:18])@net.ek(even).transpose(1,2))/6
        own = logits.softmax(2).diagonal(dim1=1,dim2=2)[...,None,None]
        eye = torch.eye(50,device=z.device,dtype=torch.bool)
        prices = []
        for sign in (-1,1):
            off = (logits+sign*.005*bump).masked_fill(eye,-torch.inf).softmax(2)
            peer = own*z+(1-own)*mix(off)
            p = model.peers.readout(net,h,peer,common,vol)
            prices.append(p[...,2]-model.peers.source.side.RATIO*p[...,1])
        return torch.stack((approx,(prices[1]-prices[0])/.01),dim=-1)
    x = model.peers.decompose(raw,4,compare).reshape(-1,2).astype(float)
    assert np.max(abs(x[:,0]-x[:,1]))<.00035
    return dict(correlation=float(np.corrcoef(x.T)[0,1]),max_difference=float(abs(x[:,0]-x[:,1]).max()))


def main():
    result = dict(finite_difference=check_derivatives(4))
    grams = []
    for day in range(4,16):
        streams = model.stage_streams(day,'rolling')
        z = model.design(streams)
        p = streams[-1][...,2]
        y = model.onset.settled.load(day,'y')[...,2]
        time = model.onset.settled.load(day,'time')
        # Remove forecast horizons straddling the lunch break or the close.
        am = np.flatnonzero(time<2401)[:-60]
        pm = np.flatnonzero(time>=2401)[:-60]
        grams.append([gram(y[ix],p[ix],z[ix]) for ix in (am,pm)])
    grams = np.stack(grams)
    np.save(model.OUT/'session_grams.npy',grams)
    for name,idx in (('market',np.arange(36)),('relative',np.arange(36,72)),('both',np.arange(72))):
        select = np.r_[0:3,idx+3]
        mat = grams[:,:,select][:,:,:,select]
        morning = [fit(g[0]) for g in mat]
        changes = []
        for d in range(1,len(mat)):
            g = mat[d,1]
            base = corr(g,np.zeros(len(idx)))
            changes.append([corr(g,w)-base for w in (morning[d],morning[d-1],np.mean(morning[:d],0))])
        changes = np.asarray(changes)
        result[name] = dict(arms=['same_morning','previous_morning','historical_mornings'],
              mean=changes.mean(0).tolist(),positive_days=(changes>0).sum(0).tolist(),days=changes.tolist())
    (model.OUT/'morning_transfer.json').write_text(json.dumps(result,indent=2))
    print({k:v.get('mean',v) for k,v in result.items()},flush=True)


if __name__=='__main__':
    torch.set_num_threads(2)
    main()
