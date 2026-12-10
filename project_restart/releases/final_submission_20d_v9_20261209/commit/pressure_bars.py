"""Frozen competition experts for quote pressure and multi-scale return bars."""

import numpy as np
import torch
from torch import nn

GROUPS=((20,21,22,23),(24,25,26,27),(28,29,30,31),(60,61),(64,65),(68,69),(72,73))
PAIRS=((41,42),(50,51),(52,53),(54,55),(56,57))
D=22
N_SIGN=5*D




class PressureNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.sign=nn.Linear(N_SIGN,96,bias=False)
        self.gate=nn.Sequential(nn.Linear(n,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.1),nn.Linear(96,96))
        self.identity=nn.Parameter(torch.zeros(50,96))
        self.factor=nn.Linear(96,24,bias=False)
        self.local=nn.Linear(144,96,bias=False)
        self.lgate=nn.Sequential(nn.Linear(144,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.14),nn.Linear(96,96))
        self.r=nn.Linear(96,6,bias=False)
        self.shared=nn.Linear(120,64,bias=False)
        self.sgate=nn.Sequential(nn.Linear(144,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.18),nn.Linear(64,64))
        self.m=nn.Linear(64,6,bias=False);self.future=nn.Linear(96,3*D,bias=False)
        self.register_buffer('port',torch.zeros(4,50));self.register_buffer('beta',torch.ones(50))
    def forward(self,x,v,opening):
        s=x[:,:,:N_SIGN]
        even=torch.cat((s.abs(),x[:,:,N_SIGN:]),2)
        h=torch.tanh(self.sign(s))*torch.sigmoid(self.gate(even)+self.identity)*2
        z=self.factor(h);f=self.port@z;m=z.mean(1,keepdim=True)
        raw=torch.cat((h,m.expand_as(z),self.port.T@f),2)
        loc=torch.tanh(self.local(raw))*torch.sigmoid(self.lgate(abs(raw)))*2
        a,b=self.r(loc).chunk(2,-1);r=(a+b*opening[:,None])*v[:,:,None];r=r-r.mean(1,keepdim=True)
        direct=torch.cat((m[:,0],f.flatten(1)),1)
        shared=torch.tanh(self.shared(direct))*torch.sigmoid(self.sgate(torch.cat((direct.abs(),z.std(1,unbiased=False)),1)))*2
        a,b=self.m(shared).chunk(2,-1);market=(a+b*opening)*v.mean(1,keepdim=True)
        return r+market[:,None]*self.beta[None,:,None],self.future(loc),r,market




BAR_FIELDS=(7,10,11,14,16,23,26,34,38,41,42,51,54,55,60,64,72,74)
BARS=6
SCALES=(1,2,4,8,12)
N_BAR=len(BAR_FIELDS)+4




class ScaleNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.bar=nn.Sequential(nn.Linear(N_BAR,28),nn.LayerNorm(28),nn.SiLU())
        self.gru=nn.GRU(28,32,batch_first=True)
        self.current=nn.Sequential(nn.Linear(100,72),nn.LayerNorm(72),nn.SiLU())
        self.encoder=nn.Sequential(nn.Linear(72+32+3,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.12))
        self.identity=nn.Parameter(torch.zeros(50,96))
        self.msg=nn.Linear(96,20)
        self.local=nn.Sequential(nn.Linear(136,72),nn.LayerNorm(72),nn.SiLU(),nn.Dropout(.13),nn.Linear(72,2))
        self.market=nn.Sequential(nn.Linear(123,72),nn.LayerNorm(72),nn.SiLU(),nn.Dropout(.18),nn.Linear(72,2))
        self.register_buffer('port',torch.zeros(4,50));self.register_buffer('beta',torch.ones(50))
    def forward(self,x,v,meta):
        grid=x[:,:,100:].reshape(-1,BARS,N_BAR)
        seq=self.bar(grid)
        tail=self.gru(seq)[1][0].reshape(len(x),50,32)
        ctx=meta[:,None,:].expand(-1,50,-1)
        z=self.encoder(torch.cat([self.current(x[:,:,:100]),tail,ctx],2))+self.identity
        msg=self.msg(z);market=msg.mean(1,keepdim=True);fac=self.port@msg
        a,b=self.local(torch.cat([z,market.expand_as(msg),self.port.T@fac],2)).unbind(-1)
        loc=(a+.45*(meta[:,0:1]-.5)*b)*v
        loc-=loc.mean(1,keepdim=True)
        q,k=self.market(torch.cat([market[:,0],msg.std(1,unbiased=False),fac.flatten(1),meta],1)).unbind(-1)
        common=(q+.45*(meta[:,0]-.5)*k)*v.mean(1)
        return loc,common



class PressureBars:
    def __init__(self):
        self.pressure = np.zeros((231,50,D),np.float64)
        self.book = np.zeros((73,50,len(BAR_FIELDS)),np.float64)
        self.energy = np.zeros((129,50),np.float64)
        self.active = np.zeros((73,50),np.float64)
        self.widths = np.array([1,4,12])
        self.positions = np.arange(BARS-1,-1,-1)

    def observe(self,raw,state):
        t = state.tick
        n = t+1
        x = raw.astype(np.float16).astype(np.float32)
        z = np.arcsinh(x)
        r = x[:,0].astype(float)-.00136
        self.energy[n%129] = self.energy[t%129]+r*r
        self.active[n%73] = self.active[t%73]+(abs(r)>.018)
        self.book[n%73] = self.book[t%73]+z[:,BAR_FIELDS]
        signed = [z[:,j] for j in (0,10,11,13,14,15,34,36,38,74)]
        signed.extend(sum(z[:,j] for j in group)/len(group) for group in GROUPS)
        signed.extend(z[:,i]-z[:,j] for i,j in PAIRS)
        s = np.stack(signed,axis=1)
        self.pressure[n%231] = self.pressure[t%231]+s
        parts = [s]
        for a,b in ((1,5),(5,20),(20,70),(70,230)):
            hi,lo = max(0,n-a),max(0,n-b)
            parts.append(((self.pressure[hi%231]-self.pressure[lo%231])/max(1,hi-lo)).astype(np.float32))
        def volatility(h,k):
            squared = self.energy[n%129]-self.energy[max(0,n-h)%129]
            return np.sqrt((k+np.maximum(0.0, squared))/(min(n,h)+k)).clip(.45,4)
        v = volatility(96,8)
        hit = (self.active[n%73]-self.active[max(0,n-64)%73])/min(n,64)
        context = [np.log(.15+v),hit]
        values = x.astype(float)
        context.extend(np.arcsinh(abs(values[:,i])+abs(values[:,j])) for i,j in PAIRS)
        context.extend(np.arcsinh(values[:,j]) for j in (7,8,9,16,37,39,40,77,78,79,80,81,82))
        context.append(np.full(50,np.exp(-t/350)))
        parts.append(np.stack(context,axis=1))
        features = np.concatenate(parts,axis=1).clip(-8,8).astype(np.float16)
        # Price, energy and active counts use the same rings for all three scales.
        vol = volatility(128,10).astype(np.float32)
        hi = np.maximum(0,n-self.widths[:,None]*self.positions)
        lo = np.maximum(0,n-self.widths[:,None]*(self.positions+1))
        length = (hi-lo).clip(1)[:,:,None]
        ret = (state.total[hi%241]-state.total[lo%241])/(np.sqrt(length)*vol)
        energy = np.sqrt(np.maximum(0.0, self.energy[hi%129]-self.energy[lo%129])/length)/vol
        hit = (self.active[hi%73]-self.active[lo%73])/length
        book = (self.book[hi%73]-self.book[lo%73])/length[...,None]
        valid = np.broadcast_to((hi-lo)[:,:,None]/self.widths[:,None,None],ret.shape)
        bars = np.concatenate((book,np.stack((np.arcsinh(ret),np.log1p(energy),hit,valid),axis=-1)),axis=-1)
        initial = np.concatenate((z[:,:83],x[:,83:]-1),axis=1)
        grid = np.concatenate((np.broadcast_to(initial,(3,50,100)),bars.transpose(0,2,1,3).reshape(3,50,-1)),axis=-1)
        meta = np.stack((np.log(self.widths)/np.log(12),np.full(3,np.exp(-t/350)),np.exp(-t/(10*self.widths))),axis=1)
        return features[None],grid.clip(-8,8).astype(np.float16),(.45+.55*vol).clip(.55,3),meta.astype(np.float32)


def forecasts(pressure,bars,state,raw,book,phase_vol,gate):
    features,bar_inputs,vol,meta = state.observe(raw,book)
    device = phase_vol.device
    def tensor(array):
        return torch.from_numpy(array).to(device=device,dtype=torch.float32)
    response = pressure(tensor(features),phase_vol,gate)[0][0]
    local,market = bars(tensor(bar_inputs),tensor(vol).expand(3,-1),tensor(meta))
    factors = local.new_tensor([.559*np.sqrt(5),.272*np.sqrt(20),.161*np.sqrt(60)])
    values = ((local+bars.beta*market[:,None])*factors[:,None]).T
    return torch.stack((response,values)).cpu().numpy()
