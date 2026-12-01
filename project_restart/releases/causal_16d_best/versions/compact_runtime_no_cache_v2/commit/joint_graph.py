"""Run current-tick experts on a shared input buffer and collect their outputs in one transfer."""
import warnings
import numpy as np
import torch
from .features import phase_features,opening_features
from .pressure_bars import PressureBars


class JointExperts:
    def __init__(self):
        self.buffer = None
        self.graph = None

    def allocate(self,device,arrays):
        sizes = np.array([a.size for a in arrays])
        offsets = np.r_[0,np.cumsum((sizes+63)//64*64)]
        self.host = np.zeros(offsets[-1],dtype=np.float32)
        self.buffer = torch.empty(len(self.host),device=device,dtype=torch.float32)
        self.host_views = [self.host[i:i+a.size].reshape(a.shape) for i,a in zip(offsets,arrays)]
        self.views = [self.buffer.narrow(0,int(i),a.size).view(a.shape) for i,a in zip(offsets,arrays)]
        self.factors = self.buffer.new_tensor([.559*np.sqrt(5),.272*np.sqrt(20),.161*np.sqrt(60)])

    def encode(self,model):
        frame,events,vol,phase,phase_vol,gate,pressure,bars,bars_vol,meta = self.views[:10]
        p = model.encoder(frame[None],events[None],vol[None])[0][0]
        v = (.45+.55*phase_vol[None]).clamp(.55,3)
        q = model.phase(phase[None],v,gate)[0][0]
        response = model.pressure(pressure,v,gate)[0][0]
        loc,m = model.bars(bars,bars_vol.expand(3,-1),meta)
        multiscale = ((loc+model.bars.beta*m[:,None])*self.factors[:,None]).T
        values = [p,q,response,multiscale]
        if model.config.get('term_curve_dim'):
            from .term_curve import predict_curve
            x,v=self.views[10:]
            values.append(predict_curve(model.curve,x[None],v[None])[0])
        if model.config.get('side_stage_dim'):
            sides,risk=self.views[10:12]
            prediction,_,logits,conditional=model.stage.side(sides[None],risk[None])
            values.append(prediction[0])
            if model.config.get('law_active'):
                from .side_law import summaries
                values.append(summaries(logits,conditional,risk[None])[0])
        return torch.cat(values,dim=1)

    def features(self,model,day,raw,x,peer_graph):
        t = model.tick
        event=day.book.observe(raw)
        phase=day.book.phase_inputs(raw)
        if t==0:
            day.pressure_bars=PressureBars()
            if model.config.get('term_curve_dim'):
                from .term_curve import CurveWindow
                day.curve_window=CurveWindow()
            model.opening.reset()
            if model.config.get('side_stage_dim'):
                model.stage.reset()
        bars=day.pressure_bars.observe(raw,day.book)
        arrays=(*event,*phase,np.array([[np.exp(-t/400)]],np.float32),*bars)
        if model.config.get('term_curve_dim'):
            arrays+=day.curve_window.observe(raw,t)
        if model.config.get('side_stage_dim'):
            arrays+=model.stage.observe(raw)
        new = self.buffer is None or self.buffer.device != x.device
        if new:
            self.allocate(x.device,arrays)
            self.graph = None
        for dest,source in zip(self.host_views,arrays):
            np.copyto(dest,source)
        self.buffer.copy_(torch.from_numpy(self.host))
        if new and x.is_cuda:
            with torch.cuda.device(x.device):
                stream=torch.cuda.Stream()
                current=torch.cuda.current_stream()
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    self.encode(model)
                current.wait_stream(stream)
                try:
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        self.output=self.encode(model)
                    self.graph=graph
                except RuntimeError as exc:
                    warnings.warn(f'Using eager expert evaluation: {exc}')
        if self.graph is None:
            values=self.encode(model)
        else:
            self.graph.replay()
            values=self.output
        joint=torch.cat((values,model.opening(x)),dim=1).cpu().numpy()
        p=joint[:,:3].copy()
        own,peer=day.book.readout(p,raw,peer_graph)
        ticks=np.array([t])
        fields=[own,peer]
        for j in (3,6,9):
            pred=joint[:,j:j+3].copy()
            fields.append(phase_features(pred[None],p[None],peer_graph,ticks))
        fields.append(opening_features(joint[:,-8:].copy()[None],peer_graph,ticks))
        if model.config.get('side_stage_dim'):
            day.side_forecast=joint[:,12:15].copy()
            day.calibrated_open=model.stage.opening(joint[:,-8:],t)
            if model.config.get('law_active'):
                day.side_law=joint[:,15:55]
        curve=joint[:,12:-8].copy() if model.config.get('term_curve_dim') else None
        return p,np.concatenate(fields,axis=-1)[0],curve
