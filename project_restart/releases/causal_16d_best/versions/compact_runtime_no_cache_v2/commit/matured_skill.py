"""Estimate a forecast's recent skill from price moves already observed in this session."""
import numpy as np


class MaturedSkill:
    block=96
    spans=((0,5),(5,20),(20,60))

    def __init__(self):
        self.count=0
        self.price=np.zeros((160,50),np.float64)
        self.signal=np.zeros((160,50,9),np.float32)
        self.level=np.zeros((2,3,9),np.float32)
        self.change=np.zeros_like(self.level)

    def update(self,price_move,event,opening,side):
        t=self.count
        slot=t%160
        self.price[slot]=self.price[(t-1)%160]+price_move
        signals=np.tanh(2*np.concatenate((event,opening,side),axis=-1))
        self.signal[slot]=signals
        if t and t%self.block==0:
            for j,(lo,hi) in enumerate(self.spans):
                first=max(0,t-self.block-hi+1)
                issued=np.arange(first+(-first)%4,t-hi+1,4)
                cash=self.price[(issued+hi)%160]-self.price[(issued+lo)%160]
                forecast=self.signal[issued%160]
                common_x=forecast.mean(1,keepdims=True)
                common_y=cash.mean(1,keepdims=True)
                for k,(x,y) in enumerate(((forecast-common_x,cash-common_y),(common_x,common_y))):
                    covariance=(x*y[...,None]).mean((0,1))
                    norm=np.sqrt((x*x).mean((0,1))*(y*y).mean()+1e-5)
                    observed=covariance/norm
                    old=self.level[k,j].copy()
                    self.level[k,j]=.78*old+.22*observed
                    self.change[k,j]=observed-old
        self.count+=1
        return signals,self.level,self.change


def design(signals,level,change,p):
    mean=signals.mean(-2,keepdims=True)
    local=signals-mean
    shared=mean
    forecast=p[...,None]
    market=forecast.mean(-2,keepdims=True)
    def panel(x,base,k):
        # Inputs may hold a single tick or an ordered batch of sampled ticks.
        slow=x[...,None,:]*level[...,k,None,:,:]
        fast=x[...,None,:]*change[...,k,None,:,:]
        return np.concatenate((base,x,slow.reshape(*x.shape[:-1],27),fast.reshape(*x.shape[:-1],27)),axis=-1)
    return panel(local,forecast-market,0),panel(shared,market,1)
