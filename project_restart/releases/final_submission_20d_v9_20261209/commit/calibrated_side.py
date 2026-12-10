"""Bid/ask expert and calibrated opening readout from the competition-only ensemble."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

FIELDS=(41,43,50,52,54,56,79,42,44,51,53,55,57,80)
RATIO=float(np.float32(.161)/np.float32(.272))

class QuoteTicks:
    def __init__(self, geometry):
        self.tick = geometry['tick'].copy()
        self.spacing = geometry['spacing']
        self.previous_spread = None

    def append(self, row):
        r = row[:, 0].astype(float)-.00136
        spread = 1+np.rint((row[:, 39].astype(float)-self.spacing[0])/self.spacing[1]).astype('int32')
        quantum = self.tick.astype(np.float32)
        ds = np.zeros(50, int) if self.previous_spread is None else (spread-self.previous_spread).astype(int)
        z = r/self.tick
        half = np.rint(z).astype(int)
        valid = (abs(z-half)<.48) & ((half-ds)%2==0) & (self.previous_spread is not None)
        bid = np.where(valid,(half-ds)*.5,0).astype(np.float32)
        ask = np.where(valid,(half+ds)*.5,0).astype(np.float32)
        single = (abs(z)>.66) & (abs(z)<1.4)
        self.tick += .11*single*(abs(r)-self.tick)
        self.previous_spread = spread
        return spread,quantum,bid,ask,valid


class QuoteFeatures:
    def __init__(self):
        self.previous_size = [None,None]
        self.last_move = np.zeros((2,50),int)
        self.energy = np.zeros((97,50))
        self.sums = np.zeros((2,281,50,26))
        self.count = 0

    def append(self, row, geometry, quotes, fields):
        tick = self.count
        n = tick+1
        spread,quantum,bid,ask,valid = quotes
        x = np.arcsinh(row[:,fields].astype(np.float32))
        bid_size,ask_size = np.split(np.tanh(((x-geometry['center'])/geometry['scale'])*.72),2,axis=1)
        def field(i):
            return np.arcsinh(row[:,i].astype(np.float32))
        signed = np.stack([field(i) for i in (0,11,26,34,36,38,64,74)],axis=-1)
        shared = np.stack((np.log1p(np.maximum(spread, 0)),np.log(quantum.clip(.01,None)),valid,
                           field(7),field(16),field(40),field(77),field(78)),axis=1)
        r = row[:,0].astype(float)-.00136
        self.energy[n%97] = self.energy[tick%97]+r*r
        energy = self.energy[n%97]-self.energy[max(0,n-96)%97]
        vol = (.45+.55*np.sqrt((8+np.maximum(0.0, energy))/(8+min(n,96)))).clip(.55,3).astype(np.float32)
        values = []
        for k,(sign,move,other,size,opposite) in enumerate(((1,bid,-ask,bid_size,ask_size),(-1,-ask,bid,ask_size,bid_size))):
            self.last_move[k,move!=0] = tick
            old = size if tick==0 else self.previous_size[k]
            flow = np.where(move[:,None]>0,1.1+size,np.where(move[:,None]<0,-(1.1+old),size-old))*valid[:,None]
            reached = np.stack((np.tanh(move/2),np.tanh(other/2),move>0,move<0,
                                np.log1p(tick-self.last_move[k])/3),axis=1)
            signal = np.concatenate((flow,size-opposite,signed*sign,reached[:,:4]),axis=1).astype(np.float32)
            cs = self.sums[k]
            # NumPy cumsum copies the first input, including the sign of a zero.
            cs[n%281] = signal if tick == 0 else cs[tick%281]+signal
            parts = [signed*sign,size,opposite,shared,reached.astype(np.float32),flow]
            for lo,hi in ((0,5),(5,22),(22,85),(85,280)):
                end,left = max(0,n-lo),max(0,n-hi)
                parts.append(((cs[end%281]-cs[left%281])/max(1,end-left)).astype(np.float32))
            values.append(np.concatenate(parts,axis=1).clip(-8,8).astype(np.float16))
            self.previous_size[k] = size
        self.count = n
        return np.stack(values,axis=1),vol

class SideNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(n,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.1),nn.Linear(96,64))
        self.stock=nn.Parameter(torch.zeros(50,64))
        self.eq=nn.Linear(64,18);self.ek=nn.Linear(64,18)
        self.oq=nn.Linear(64,18,bias=False);self.ok=nn.Linear(64,18,bias=False)
        self.values=nn.Linear(64,32)
        self.head=nn.Sequential(nn.Linear(64*3+32*2,100),nn.LayerNorm(100),nn.SiLU(),nn.Dropout(.14),nn.Linear(100,4*6))
        self.register_buffer('tick',torch.zeros(50));self.register_buffer('spacing',torch.zeros(2))
        self.register_buffer('center',torch.zeros(14));self.register_buffer('scale',torch.ones(14))

    def forward(self,xx,v):
        h=self.encoder(xx)+self.stock[None,:,None,:]
        odd=h[:,:,0]-h[:,:,1];even=h.mean(2)
        score=self.eq(even)@self.ek(even).transpose(1,2)+self.oq(odd)@self.ok(odd).transpose(1,2)
        attn=(score/6).softmax(2)
        z=self.values(h);peer=torch.einsum('bij,bjsd->bisd',attn,z)
        market=z.mean(1,keepdim=True).expand_as(z)
        ctx=torch.cat((h,h.flip(2),h-h.flip(2),peer,market),axis=-1)
        law=self.head(ctx).float().reshape(*h.shape[:3],4,6)
        logits=law[...,:3];part=law[...,3:]
        mean=torch.stack((-.20-F.softplus(part[...,0]),.20*part[...,1].tanh(),.20+F.softplus(part[...,2])),dim=-1)
        expected=(mean*logits.softmax(-1)).sum(-1)
        mid=(expected[:,:,0]-expected[:,:,1])*.5*v[:,:,None]
        p=torch.stack((mid[:,:,0],mid[:,:,1],.57*mid[:,:,2]+.43*(RATIO*mid[:,:,1]+mid[:,:,3])),axis=-1)
        return p,expected,logits,mean


class CalibratedSide(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.side=SideNet(width)
        for name,shape in [('projection',(50,50)),('mix',(3,2,1)),('offsets',(2,2)),
                           ('coef',(30,3)),('adjust',(12,3)),('weights',(2,12,3))]:
            self.register_buffer(name,torch.zeros(shape))

    def reset(self):
        self.geometry={k:getattr(self.side,k).cpu().numpy() for k in ('tick','spacing','center','scale')}
        self.calibration={k:getattr(self,k).cpu().numpy() for k in ('projection','mix','offsets','coef','adjust','weights')}
        self.ticks=QuoteTicks(self.geometry)
        self.features=QuoteFeatures()
        self.total=np.zeros((257,50,3),np.float64)

    def observe(self,frame):
        row=frame.astype(np.float16)
        return self.features.append(row,self.geometry,self.ticks.append(row),FIELDS)

    def opening(self,values,t):
        params=self.calibration
        offset=params['offsets']
        coeff=np.clip(offset[:,0]+offset[:,1]*np.float32(np.exp(-t/256)),-.35,.35)
        short=.5*(values[:,:2]+values[:,2:4])+coeff*(values[:,:2]-values[:,2:4])
        first,second=values[:,5:6],values[:,7:8]
        experts=.5*np.concatenate((first+second,first-second),axis=1)
        market=experts.mean(0,keepdims=True)
        relative=experts-market
        factors=params['projection']@relative
        mix=params['mix']
        q=experts[:,:1]+market@mix[0]+factors@mix[1]+(relative-factors)@mix[2]
        medium=short[:,1:2]
        long=.5*(medium+q)+.25*(medium.mean(0)-q.mean(0))
        base=np.concatenate((short,long),axis=1)
        n=t+1
        self.total[n%257]=self.total[t%257]+base
        parts=[]
        for h in (1,4,16,64,256):
            avg=((self.total[n%257]-self.total[max(0,n-h)%257])/min(n,h)).astype(np.float32)
            m=avg.mean(0)
            parts.extend((avg-m,np.broadcast_to(m,avg.shape)))
        rel=base-base.mean(0)
        strength=(abs(rel)/np.sqrt((rel*rel).mean(0)).clip(.01)).clip(max=3)-1
        curved=(rel[:,:,None]*strength[:,None,:]).reshape(50,9)
        adjust=np.concatenate((rel,curved-curved.mean(0)),axis=1)
        return base+.5*(np.concatenate(parts,axis=1)@params['coef']+adjust@params['adjust'])

    def refine(self,p,side,opening,t):
        parts=[]
        phase=np.float32(np.exp(-t/400))
        for expert in (side,opening):
            delta=expert-p
            parts.extend((delta,delta*phase))
        x=np.concatenate(parts,axis=1)
        m=x.mean(0,keepdims=True)
        local,market=self.calibration['weights']
        return p+(x-m)@local+m@market
