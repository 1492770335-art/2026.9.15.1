"""Learn which fields predict subsequent innovations left over after each field's own autoregression."""
import sys
import json
from functools import lru_cache
import numpy as np
import torch
import experiment_dense_market_conditional_graph_risk_v1
import experiment_dense_predictable_book_changes_v1 as changes

features,ref,tower,rel,onset,strip = changes.features,changes.ref,changes.tower,changes.rel,changes.onset,changes.strip
REFERENCE,read_p,TARGETS = changes.REFERENCE,changes.read_p,changes.TARGETS
OUT = REFERENCE.parent/'dense_cross_feature_innovations_v1'
ARMS = ('forecast_cross_field_news','remaining_innovation','predicted_change_times_recent_error')
K,LAGS = changes.K,changes.LAGS


@lru_cache(maxsize=1)
def coordinates():
    center,scale,groups = changes.moment_rows()
    params = []
    for halves in groups.transpose(1,0,2,3):
        g = halves.mean(0)
        ar = np.zeros((200,100))
        for k in range(100):
            ix = [k,100+k]
            cov = g[np.ix_(ix,ix)]
            ar[ix,k] = np.linalg.solve(cov+.0001*np.eye(2),g[ix,200+k])
        residual = np.vstack((-ar,np.eye(100)))
        A,B = features.whiten(g[:200,:200]),features.whiten(residual.T@g@residual)
        u,_,v = np.linalg.svd(A.T@g[:200]@residual@B,full_matrices=False)
        X,Y = A@u[:,:24],B@v[:24].T
        slopes,merits = [],[]
        for moment in halves:
            cov = np.diag(X.T@moment[:200]@residual@Y)
            varx = np.diag(X.T@moment[:200,:200]@X).clip(1e-9)
            vary = np.diag(Y.T@residual.T@moment@residual@Y).clip(1e-9)
            slopes.append(cov/varx)
            merits.append(cov/np.sqrt(varx*vary))
        idx = np.argsort(np.minimum(*merits))[-K:]
        Y = Y[:,idx]
        params.append((X[:,idx]*np.minimum(*slopes)[idx].clip(0),Y,ar@Y))
    return center,scale,params


def blocks(raw,grid,p,stride=1,offset=0,coords=None):
    center,scale,pars = coordinates() if coords is None else coords
    for a,b in rel.fields.parent.sessions(grid):
        times = np.arange(a+offset,b,stride)
        for lo in range(0,len(times),180):
            t = times[lo:lo+180]
            now = features.state(raw[t],center,scale).astype(float)
            news,errors = [],[]
            for h,(W,Y,AR) in zip(LAGS,pars):
                old,older = [features.state(raw[np.maximum(t-dt,a)],center,scale).astype(float) for dt in (h,2*h)]
                pred = now@W[:100]+(now-old)@W[100:]
                total = AR+W
                prior = old@total[:100]+(old-older)@total[100:]
                news.append(pred)
                errors.append((now-old)@Y-prior)
            f,e = np.concatenate(news,2),np.concatenate(errors,2)
            yield t,np.concatenate((p[t],f,e,f*np.tanh(e)),axis=2)


@lru_cache(maxsize=12)
def record(day):
    return features.score_record(day,blocks)


def train(end):
    return features.fit_rows(np.stack([record(d) for d in range(4,end)]))


def signals(raw,grid,p,bank):
    return features.signals(raw,grid,p,bank,blocks)


def packed_encoder():
    center,scale,params = coordinates()
    return dict(enc_center=center,enc_scale=scale,enc_cross=np.stack([p[0] for p in params]),
                enc_future=np.stack([p[1] for p in params]),enc_ar=np.stack([p[2] for p in params]))


def predict(raw,grid,p,params):
    if 'enc_center' not in params:
        return strip.evaluation.apply(sys.modules[__name__],raw,grid,p,params)
    coords = (params['enc_center'],params['enc_scale'],list(zip(params['enc_cross'],params['enc_future'],params['enc_ar'])))
    def loaded(raw,grid,p):
        yield from blocks(raw,grid,p,coords=coords)
    z = features.signals(raw,grid,p,params['bank'],loaded)
    q = p.copy()
    for i,j in enumerate(params['choices']):
        if j>=0:
            q[...,TARGETS[i]] += (params['strengths'][j,i]*z[...,j,i]).astype(q.dtype)
    return q


def train_rolling():
    strip.evaluation.rolling(sys.modules[__name__])
    if json.loads((OUT/'rolling.json').read_text())['selected']:
        with np.load(OUT/'weights.npz') as file:
            params = dict(file)
        np.savez(OUT/'weights.npz',**params,**packed_encoder())


if __name__=='__main__':
    torch.set_num_threads(2)
    train_rolling()
