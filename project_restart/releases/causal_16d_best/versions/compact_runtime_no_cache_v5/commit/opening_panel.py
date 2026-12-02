"""Share causal input windows among the trained market, peer TCN and peer LRU encoders."""
import warnings
import torch
from torch import nn
from .opening_blocks import _GRU300,PeerTCN,PeerLRU,_market_frame,_normalized_frame,_push_history


class OpeningPanel(nn.Module):
    def __init__(self,seeds=1):
        super().__init__()
        self.market = nn.ModuleList([_GRU300(128) for _ in range(4)])
        self.tcn = PeerTCN('local')
        self.lru = PeerLRU()
        self.more_market = nn.ModuleList(nn.ModuleList(_GRU300(128) for _ in range(4)) for _ in range(seeds-1))
        self.more_tcn = nn.ModuleList(PeerTCN('local') for _ in range(seeds-1))
        self.more_lru = nn.ModuleList(PeerLRU() for _ in range(seeds-1))
        self.register_buffer('norm_mu',torch.zeros(83))
        self.register_buffer('norm_sd',torch.ones(83))
        self.register_buffer('scale_reference',torch.ones(()))
        self.register_buffer('peer_graph',torch.zeros(50,50))
        self.window = 16
        self.captured = None
        self.capture_disabled = False
        self.reset()

    def reset(self):
        self.norm_mean = self.norm_var = None
        self.raw_history = self.normalized_history = self.peer_history = None
        self.scale_state = None

    def forward(self,x):
        z = _normalized_frame(self,x)
        m = _market_frame(z)
        raw = _push_history(self,'raw_history',_market_frame(x))
        norm = _push_history(self,'normalized_history',m)
        peers = (self.peer_graph@z-z.mean(0,keepdim=True)).to(torch.float16).float()
        hist = _push_history(self,'peer_history',torch.cat((m,peers),-1))
        r = x[:,0].to(torch.float16).double()
        if self.scale_state is None:
            self.scale_state = self.scale_reference.double().square().expand(50).clone()
        self.scale_state += (2./65.)*(r.square()-self.scale_state)
        sd = (self.scale_state.sqrt()/self.scale_reference).clamp(.5,2.).float()[:,None]
        inputs = (raw,norm,hist)
        if self.more_market and x.is_cuda and not self.training and not self.capture_disabled:
            values = self.run_captured(inputs)
        else:
            values = self.encode(*inputs)
        return torch.cat((values[:,:4],values[:,4:]*sd),1)

    def run_captured(self,inputs):
        # The inputs have fixed shapes. Copy the current tick's windows into
        # the captured graph; only the kernel launch sequence is reused.
        if self.captured is None or self.captured[0][0].device!=inputs[0].device:
            buffers = tuple(x.contiguous().clone() for x in inputs)
            with torch.cuda.device(inputs[0].device):
                current = torch.cuda.current_stream()
                warmup = torch.cuda.Stream()
                warmup.wait_stream(current)
                with torch.cuda.stream(warmup):
                    self.encode(*buffers)
                current.wait_stream(warmup)
                try:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        output = self.encode(*buffers)
                except RuntimeError as exc:
                    self.capture_disabled = True
                    warnings.warn(f'Falling back to eager opening encoders: {exc}')
                    return self.encode(*inputs)
            self.captured = buffers,graph,output
        buffers,graph,output = self.captured
        for dest,source in zip(buffers,inputs):
            dest.copy_(source)
        graph.replay()
        return output

    def encode(self,raw,norm,hist):
        panels = (raw,raw,norm,norm)
        main = torch.cat([net(panel) for net,panel in zip(self.market,panels)],1)
        tcn,lru = self.tcn(hist),self.lru(hist)
        if self.more_market:
            market = [torch.cat([net(panel) for net,panel in zip(members,panels)],1) for members in self.more_market]
            main = torch.stack([main,*market]).mean(0)
            tcn = torch.stack([tcn,*[net(hist) for net in self.more_tcn]]).mean(0)
            lru = torch.stack([lru,*[net(hist) for net in self.more_lru]]).mean(0)
        return torch.cat((main,tcn,lru),1)
