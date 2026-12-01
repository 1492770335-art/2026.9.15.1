"""Competition-only quote-event GRU with a causal endpoint and peer readout."""
import weakref
import numpy as np
import torch
from torch import nn
from .base import BaseModel
from .features import BookState, phase_features, opening_features
from .partial_curve import PartialCurve


# Encoder architecture of experiment_quote_event_gru_v1, compatible with its training checkpoints.
class EventNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.encoder=nn.Sequential(nn.Linear(n+4,56),nn.LayerNorm(56),nn.SiLU())
        self.rnn=nn.GRU(56,64,batch_first=True)
        self.current=nn.Sequential(nn.Linear(n,64),nn.LayerNorm(64),nn.SiLU())
        self.message=nn.Linear(128,32)
        self.head=nn.Sequential(nn.LayerNorm(192),nn.Linear(192,112),nn.SiLU(),nn.Dropout(.16),nn.Linear(112,3))
        self.common=nn.Sequential(nn.Linear(160,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.22),nn.Linear(64,3))
        self.register_buffer('port',torch.zeros(4,50))
        self.register_buffer('beta',torch.ones(50))
    def forward(self,x,events,vol):
        b,s,k,_=events.shape
        encoded=self.encoder(events).reshape(b*s,k,-1)
        _,last=self.rnn(encoded)
        h=torch.cat((self.current(x),last[0].reshape(b,s,-1)),dim=-1)
        v=self.message(h);m=v.mean(1,keepdim=True);factors=self.port@v
        local=self.head(torch.cat((h,m.expand_as(v),self.port.T@factors),dim=-1))*vol[:,:,None]
        local=local-local.mean(1,keepdim=True)
        market=self.common(torch.cat((m[:,0],factors.flatten(1)),dim=1))*vol.mean(1,keepdim=True)
        return local+self.beta[None,:,None]*market[:,None,:],local,market


class BookNet(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.current=nn.Sequential(nn.Linear(n,144),nn.LayerNorm(144),nn.SiLU(),nn.Dropout(.12),nn.Linear(144,96))
        self.stock=nn.Parameter(torch.zeros(50,96))
        self.norm=nn.LayerNorm(96)
        self.attn=nn.MultiheadAttention(96,4,dropout=.1,batch_first=True)
        self.factors=nn.Linear(96,24)
        self.reg=nn.Sequential(nn.Linear(144,96),nn.LayerNorm(96),nn.SiLU(),nn.Dropout(.15))
        self.idio=nn.Linear(96,6)
        self.market=nn.Sequential(nn.Linear(144,64),nn.LayerNorm(64),nn.SiLU(),nn.Dropout(.2),nn.Linear(64,6))
        self.aux=nn.Linear(96,66)
        self.register_buffer('port',torch.zeros(4,50));self.register_buffer('beta',torch.ones(50))
    def forward(self,x,vol,gate):
        h=self.current(x)+self.stock
        n=self.norm(h)
        h=h+self.attn(n,n,n,need_weights=False)[0]
        z=self.factors(h);f=self.port@z;m=z.mean(1,keepdim=True)
        out=self.reg(torch.cat((h,self.port.T@f,m.expand_as(z)),axis=2))
        a,b=self.idio(out).chunk(2,dim=-1)
        loc=(a+gate[:,None,:]*b)*vol[:,:,None]
        loc=loc-loc.mean(1,keepdim=True)
        a,b=self.market(torch.cat((m[:,0],z.std(1,unbiased=False),f.flatten(1)),dim=1)).chunk(2,dim=-1)
        market=(a+gate*b)*vol.mean(1,keepdim=True)
        return loc+self.beta[None,:,None]*market[:,None,:],self.aux(out),loc,market


class LiveDay:
    def __init__(self):
        self.reset()

    def reset(self):
        self.book = BookState()
        self.previous = self.result = None
        self.pressure_bars = None


class CompactEventModel(BaseModel):
    engines = weakref.WeakValueDictionary()

    def __init__(self, config):
        super().__init__(config)
        self.target = config['target']
        self.encoder = EventNet(109)
        self.phase = BookNet(config['phase_dim']) if 'phase_dim' in config else None
        self.opening = None
        if config.get('opening_panel'):
            from .opening_panel import OpeningPanel
            self.opening = OpeningPanel(config.get('opening_seeds',1))
        self.pressure = None
        if 'pressure_dim' in config:
            from .pressure_bars import PressureNet,ScaleNet
            self.pressure = PressureNet(config['pressure_dim'])
            self.bars = ScaleNet()
        self.register_buffer('graph',torch.zeros(50,50,dtype=torch.float64))
        self.register_buffer('relative',torch.zeros(config['dims'],3))
        self.register_buffer('common',torch.zeros(config['dims'],3))
        self.day = None
        self.tick = 0
        self.arrays = None
        self.executor = None
        self.partial_curve = PartialCurve()
        if config.get('matured_skill_y3'):
            self.register_buffer('skill_weights',torch.zeros(2,64))
        if config.get('book_cycle_targets'):
            self.register_buffer('cycle_market',torch.zeros(20,26,3,dtype=torch.float64))
            self.register_buffer('cycle_stocks',torch.zeros(20,25,3,dtype=torch.float64))
        if config.get('peer_settlement_y3'):
            self.register_buffer('settlement_maps',torch.zeros(3,50,50,dtype=torch.float64))
            self.register_buffer('settlement_coeff',torch.zeros(3,2,dtype=torch.float64))
            self.register_buffer('missing_row',torch.zeros(100,dtype=torch.float16))
        if config.get('side_stage_dim'):
            from .calibrated_side import CalibratedSide
            self.stage=CalibratedSide(config['side_stage_dim'])
            if config.get('law_active'):
                self.register_buffer('law_weights',torch.zeros(2,100,3))
            if config.get('book_path_active'):
                self.register_buffer('book_weights',torch.zeros(2,132,3))
            if config.get('portfolio_lags_y3'):
                self.register_buffer('sender_basis',torch.zeros(9,50))
                self.register_buffer('portfolio_weights',torch.zeros(270,50))
            if config.get('pair_margins_y3'):
                self.register_buffer('pair_weights',torch.zeros(16))
            if config.get('temporal_student_y3'):
                from .temporal_student import Student
                self.student=Student()
        if config.get('term_curve_dim'):
            from .term_curve import CurveNet
            self.curve = CurveNet(config['term_curve_dim'])
            self.register_buffer('curve_weights',torch.zeros(2,13,3))
        if config.get('stock_response') or config.get('tree_shape'):
            self.register_buffer('projectors',torch.zeros(2,50,50))
        if config.get('stock_response'):
            self.register_buffer('stock_weights',torch.zeros(50,36))
        if config.get('tree_shape'):
            count,depth = config['tree_shape']
            self.register_buffer('tree_features',torch.zeros(count,depth,dtype=torch.long))
            self.register_buffer('tree_borders',torch.zeros(count,depth))
            self.register_buffer('tree_leaves',torch.zeros(count,2**depth,dtype=torch.float64))
            self.register_buffer('tree_scale',torch.zeros((),dtype=torch.float64))
            self.register_buffer('tree_bias',torch.zeros((),dtype=torch.float64))

    def reset(self):
        self.tick = 0
        self.partial_curve.reset()
        if self.day is not None and self.day.book.tick >= 0:
            self.day.reset()

    def _fields(self,raw,x,day,graph):
        frame,events,vol = day.book.observe(raw)
        args = [torch.from_numpy(a).unsqueeze(0).to(x.device) for a in (frame,events,vol)]
        p = self.encoder(*args)[0][0].cpu().numpy()
        own,peer = day.book.readout(p,raw,graph)
        feats = np.concatenate((own,peer),axis=-1)[0]
        if self.phase is not None:
            panel,vol = day.book.phase_inputs(raw)
            gate = torch.tensor([[np.exp(-self.tick/400)]],dtype=torch.float32,device=x.device)
            phase_vol = (.45+.55*torch.from_numpy(vol[None]).to(x.device)).clamp(.55,3)
            q = self.phase(torch.from_numpy(panel[None]).to(x.device),phase_vol,gate)[0][0].cpu().numpy()
            extra = phase_features(q[None],p[None],graph,np.array([self.tick]))
            feats = np.concatenate((feats,extra[0]),axis=1)
            if self.pressure is not None:
                from .pressure_bars import PressureBars,forecasts
                if day.pressure_bars is None:
                    day.pressure_bars = PressureBars()
                group = forecasts(self.pressure,self.bars,day.pressure_bars,raw,day.book,phase_vol,gate)
                fields = [phase_features(value[None],p[None],graph,np.array([self.tick]))[0] for value in group]
                feats = np.concatenate((feats,*fields),axis=1)
        if self.opening is not None:
            if self.tick==0:
                self.opening.reset()
            opened = self.opening(x).cpu().numpy()
            feats = np.concatenate((feats,opening_features(opened[None],graph,np.array([self.tick]))[0]),axis=1)
        return p,feats

    @torch.inference_mode()
    def predict(self,x):
        if self.day is None:
            key = self.config['weights_id'],str(x.device)
            self.day = self.engines.get(key)
            if self.day is None:
                self.day = LiveDay()
                self.engines[key] = self.day
            self.arrays = tuple(a.detach().cpu().numpy() for a in (self.graph,self.relative,self.common))
            if self.config.get('law_active'):
                self.law_readout=self.law_weights.cpu().numpy()
            if self.config.get('book_path_active'):
                self.book_readout=self.book_weights.cpu().numpy()
            if self.config.get('matured_skill_y3'):
                self.skill_readout=self.skill_weights.cpu().numpy()
            if self.config.get('pair_margins_y3'):
                self.pair_readout=self.pair_weights.cpu().numpy()
            if self.config.get('term_curve_dim'):
                self.curve_readout = self.curve_weights.cpu().numpy()
            if self.config.get('stock_response'):
                self.stock_arrays = self.projectors.cpu().numpy(),self.stock_weights.cpu().numpy()
            if self.config.get('tree_shape'):
                self.tree_projects = self.projectors.cpu().numpy()
                self.tree_tables = tuple(getattr(self,'tree_'+name).cpu().numpy()
                                         for name in ('features','borders','leaves','scale','bias'))
        day = self.day
        if self.tick == day.book.tick:
            if not torch.equal(x,day.previous):
                raise ValueError('Heads received different stock frames')
        elif self.tick == day.book.tick+1:
            graph,relative,common = self.arrays
            raw = x.detach().cpu().numpy()
            if self.config.get('joint_graph'):
                from .joint_graph import JointExperts
                if self.executor is None:
                    self.executor = JointExperts()
                p,feats,curve = self.executor.features(self,day,raw,x,graph)
            else:
                p,feats = self._fields(raw,x,day,graph)
                curve = None
            avg = feats.mean(0,keepdims=True)
            correction = (feats-avg)@relative+avg@common
            if self.config.get('stock_response'):
                from .stock_response import signals
                projectors,weights = self.stock_arrays
                correction[:,2] += (signals(feats,p,projectors)*weights).sum(-1)
            day.base = p
            result = p+correction
            if self.config.get('tree_shape'):
                from .y3_trees import inputs,predict
                z = inputs(feats,p,result,self.tree_projects)
                change = predict(self.tree_tables,z)
                if self.config.get('tree_relative_only'):
                    change -= change.mean()
                result[:,2] += change
            if curve is not None:
                from .term_curve import curve_difference
                diff = curve_difference(curve,result)
                avg_curve = diff.mean(0,keepdims=True)
                result += (diff-avg_curve)@self.curve_readout[0]+avg_curve@self.curve_readout[1]
            if self.config.get('side_stage_dim'):
                result=self.stage.refine(result,day.side_forecast,day.calibrated_open,self.tick)
                if self.config.get('law_active'):
                    from .side_law import design
                    signals=design(day.side_law,result)
                    center=signals.mean(0,keepdims=True)
                    calibrated=result
                    result=calibrated+((signals-center)@self.law_readout[0]+center@self.law_readout[1])
                    if self.config.get('pair_margins_y3'):
                        from .pair_margins import pair_fields
                        fields=pair_fields(p,day.calibrated_open,day.side_forecast,calibrated,result)
                        result[:,2]+=fields@self.pair_readout
                if self.config.get('book_path_active'):
                    center=day.book_path.mean(0,keepdims=True)
                    result+=(day.book_path-center)@self.book_readout[0]+center@self.book_readout[1]
                if self.config.get('portfolio_lags_y3'):
                    result[:,2]+=day.portfolio_delta
                if self.config.get('matured_skill_y3'):
                    from .matured_skill import MaturedSkill,design as skill_design
                    if self.tick==0:
                        day.skill=MaturedSkill()
                    info=day.skill.update(raw[:,0].astype(np.float16).astype(float)-.00136,p,day.calibrated_open,day.side_forecast)
                    relative,common=skill_design(*info,result[:,2])
                    result[:,2]+=relative@self.skill_readout[0]+common@self.skill_readout[1]
                if self.config.get('book_cycle_targets'):
                    from .book_cycle import BookCycle
                    if self.tick==0:
                        day.cycle=BookCycle(self.config['cycle_shift'],self.cycle_market.cpu().numpy(),self.cycle_stocks.cpu().numpy())
                    result+=day.cycle.predict(raw,self.tick)
                if self.config.get('peer_settlement_y3'):
                    from .peer_settlement import Settlement,peer_signal
                    if self.tick==0:
                        day.settlement=Settlement(self.config['settlement_rate'],self.settlement_coeff.cpu().numpy(),self.missing_row.cpu().numpy())
                        day.settlement_maps=self.settlement_maps.cpu().numpy()
                    q=.5*(day.calibrated_open[:,1]+day.side_forecast[:,1])
                    filtered=day.settlement.update(raw,q,self.tick)
                    result[:,2]+=peer_signal(filtered[...,0],day.settlement_maps)
                if self.config.get('temporal_student_y3'):
                    local,market=self.config['temporal_student_y3']
                    difference=day.student_forecast-result[:,2]
                    mean=difference.mean()
                    result[:,2]+=local*(difference-mean)+market*mean
            result = self.partial_curve.update(raw, result)
            day.result = torch.from_numpy(result).to(x.device)
            day.previous = x.detach().clone()
        else:
            raise ValueError('Forecast heads are out of step')
        self.tick += 1
        return day.result[:,self.target:self.target+1]
