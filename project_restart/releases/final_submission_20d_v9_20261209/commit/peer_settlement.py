"""Apply the original twenty-tick settlement and peer precision maps to current compact forecasts."""
import numpy as np


DECAY=np.exp(-2.5/np.array([64.,128.,256.]))


class Settlement:
    def __init__(self,rate,coeff,missing_row):
        self.rate=float(rate)
        self.coeff=coeff
        self.template=missing_row
        self.reset()

    def reset(self):
        self.tick=0
        self.level=np.zeros((21,50))
        self.issued=np.zeros((21,50))
        self.last_missing=np.full(50,-1)
        self.filtered=np.zeros((3,50,3))

    def update(self,raw,medium,t):
        if t==2401:
            self.reset()
        n=self.tick
        slot=n%21
        frame=raw.astype(np.float16,copy=False)
        self.level[slot]=self.level[(n-1)%21]+np.log1p(np.maximum(self.rate*(frame[:,0].astype(float)-.00136), -0.99))
        self.issued[slot]=medium
        self.last_missing[np.all(frame==self.template,axis=-1)]=n
        signal=np.zeros((50,3))
        if n>=20:
            prev=(n-20)%21
            cash=(self.level[slot]-self.level[prev])*(self.coeff[2,1]/self.rate)
            pred=self.issued[prev]*(self.coeff[2,1]/self.coeff[1,1])
            signal=np.tanh(2*np.stack((cash-pred,cash,pred),axis=-1))*(self.last_missing<n-20)[:,None]
        self.filtered=DECAY[:,None,None]*self.filtered+(1-DECAY[:,None,None])*signal
        self.tick+=1
        return self.filtered


def peer_signal(filtered,maps):
    # Shape (..., three decay scales, 50) for a single chosen source.
    prediction=np.einsum('...hi,hij->...j',filtered,maps)/3
    return prediction-prediction.mean(-1,keepdims=True)
