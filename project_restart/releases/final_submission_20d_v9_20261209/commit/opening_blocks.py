"""Opening encoder definitions from the original competition-only release."""

import math
import torch
from torch import nn
from torch.nn import functional as F

class _GRU300(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.gru = nn.GRU(300, hidden, batch_first=True)
        self.output = nn.Linear(hidden, 1)
    def forward(self, x):
        h, _ = self.gru(x)
        return self.output(h[:, -1])

def _normalized_frame(self, x):
    xq = x.to(torch.float16).float()
    if self.norm_mean is None:
        self.norm_mean = self.norm_mu[None].expand(50, -1).clone()
        self.norm_var = self.norm_sd.square()[None].expand(50, -1).clone()
    diff = xq[:, :83]-self.norm_mean
    z = (diff/torch.sqrt(torch.maximum(self.norm_var, .25*self.norm_sd.square()))).clamp(-6, 6)
    result = torch.cat([z, xq[:, 83:]], -1).to(torch.float16).float()
    self.norm_mean = self.norm_mean+(2.0/65.0)*diff
    self.norm_var = (1-2.0/65.0)*self.norm_var+(2.0/65.0)*diff*diff
    return result

def _market_frame(x):
    m=x.mean(0,keepdim=True);s=x.std(0,keepdim=True)
    return torch.cat([x,m.expand_as(x),s.expand_as(x)],-1)

def _push_history(self,name,x):
    previous=getattr(self,name)
    h=x[:,None] if previous is None else torch.cat([previous,x[:,None]],1)
    h=h[:,-self.window:].detach();setattr(self,name,h)
    return F.pad(h,(0,0,self.window-h.shape[1],0))

DILATIONS = {'dilated': (1, 2, 4, 8), 'local': (1, 1, 1, 1)}

class CausalGatedBlock(nn.Module):

    def __init__(self, dilation):
        super().__init__()
        self.dilation = int(dilation)
        self.norm = nn.LayerNorm(128)
        self.expand = nn.Linear(128, 192)
        self.depthwise = nn.Conv1d(192, 192, kernel_size=2, dilation=self.dilation, groups=192)
        self.project = nn.Linear(96, 128)

    def forward(self, x):
        expanded = self.expand(self.norm(x)).transpose(1, 2)
        temporal = self.depthwise(F.pad(expanded, (self.dilation, 0))).transpose(1, 2)
        (content, gate) = temporal.chunk(2, dim=-1)
        return x + self.project(F.silu(content) * torch.sigmoid(gate))

class PeerTCN(nn.Module):

    def __init__(self, mode='dilated'):
        super().__init__()
        if mode not in DILATIONS:
            raise ValueError(f'Unknown TCN mode: {mode}')
        self.mode = mode
        self.head1 = nn.Linear(128, 1)
        self.head2 = nn.Linear(128, 1)
        self.input = nn.Linear(400, 128)
        with torch.no_grad():
            self.input.weight[:, 300:] = 0
        self.blocks = nn.ModuleList([CausalGatedBlock(dilation) for dilation in DILATIONS[mode]])

    def encode_sequence(self, x):
        """Encode [B,T,400] to [B,T,128], with only causal per-frame operations."""
        if x.ndim != 3 or x.shape[0] < 1 or x.shape[1] < 1 or (x.shape[2] != 400):
            raise ValueError('Expected a nonempty tensor shaped [batch,time,400]')
        hidden = self.input(x)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, x):
        last = self.encode_sequence(x)[:, -1]
        return torch.cat((self.head1(last), self.head2(last)), dim=-1)

class ComplexDiagonalLRU(nn.Module):

    def __init__(self, d_model=128, state_size=72):
        super().__init__()
        self.d_model = d_model
        self.state_size = state_size
        radius = torch.sqrt(torch.rand(state_size) * (0.99 ** 2 - 0.8 ** 2) + 0.8 ** 2)
        phase = (torch.rand(state_size) * (2 * math.pi)).clamp_min(1e-06)
        self.nu_log = nn.Parameter(torch.log(-torch.log(radius)))
        self.theta_log = nn.Parameter(torch.log(phase))
        self.gamma_log = nn.Parameter(0.5 * torch.log1p(-radius.square()))
        self.B_r = nn.Parameter(torch.randn(state_size, d_model) / math.sqrt(2 * d_model))
        self.B_i = nn.Parameter(torch.randn(state_size, d_model) / math.sqrt(2 * d_model))
        self.C_r = nn.Parameter(torch.randn(d_model, state_size) / math.sqrt(state_size))
        self.C_i = nn.Parameter(torch.randn(d_model, state_size) / math.sqrt(state_size))
        self.Dskip = nn.Parameter(torch.randn(d_model))

    def eigenvalues(self):
        radius = torch.exp(-torch.exp(self.nu_log))
        phase = torch.exp(self.theta_log)
        return (radius * torch.cos(phase), radius * torch.sin(phase))

    def _drive(self, u):
        if u.ndim != 3 or u.shape[-1] != self.d_model or u.shape[1] == 0:
            raise ValueError('Expected a nonempty B,T,d_model input')
        gamma = self.gamma_log.exp()
        return (F.linear(u, self.B_r) * gamma, F.linear(u, self.B_i) * gamma)

    def scan_states(self, u):
        """Inclusive doubling scan, four stages for a 16-step window."""
        (h_r, h_i) = self._drive(u)
        (power_r, power_i) = self.eigenvalues()
        offset = 1
        while offset < u.shape[1]:
            previous_r = F.pad(h_r[:, :-offset], (0, 0, offset, 0))
            previous_i = F.pad(h_i[:, :-offset], (0, 0, offset, 0))
            (h_r, h_i) = (h_r + power_r * previous_r - power_i * previous_i, h_i + power_r * previous_i + power_i * previous_r)
            (power_r, power_i) = (power_r.square() - power_i.square(), 2 * power_r * power_i)
            offset *= 2
        return (h_r, h_i)

    def _output(self, u, h_r, h_i):
        return F.linear(h_r, self.C_r) - F.linear(h_i, self.C_i) + self.Dskip * u

    def forward(self, u):
        return self._output(u, *self.scan_states(u))

    def sequential_reference(self, u):
        """Slow zero-initial-state reference for CPU tests, never training."""
        (drive_r, drive_i) = self._drive(u)
        (lambda_r, lambda_i) = self.eigenvalues()
        previous_r = torch.zeros_like(drive_r[:, 0])
        previous_i = torch.zeros_like(drive_i[:, 0])
        (states_r, states_i) = ([], [])
        for t in range(u.shape[1]):
            (previous_r, previous_i) = (lambda_r * previous_r - lambda_i * previous_i + drive_r[:, t], lambda_r * previous_i + lambda_i * previous_r + drive_i[:, t])
            states_r.append(previous_r)
            states_i.append(previous_i)
        return self._output(u, torch.stack(states_r, dim=1), torch.stack(states_i, dim=1))

class LRUBlock(nn.Module):

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(128)
        self.lru = ComplexDiagonalLRU(128, 72)
        self.gate = nn.Linear(128, 200)
        self.output = nn.Linear(100, 128)

    def _finish(self, x, recurrent):
        (a, b) = self.gate(recurrent).chunk(2, dim=-1)
        return x + self.output(F.silu(a) * torch.sigmoid(b))

    def forward(self, x):
        return self._finish(x, self.lru(self.norm(x)))

    def sequential_reference(self, x):
        return self._finish(x, self.lru.sequential_reference(self.norm(x)))

class PeerLRU(nn.Module):

    def __init__(self):
        super().__init__()
        self.head1 = nn.Linear(128, 1)
        self.head2 = nn.Linear(128, 1)
        self.input = nn.Linear(400, 128)
        with torch.no_grad():
            self.input.weight[:, 300:] = 0
        self.blocks = nn.ModuleList([LRUBlock(), LRUBlock()])

    def encode_sequence(self, x):
        if x.ndim != 3 or x.shape[-1] != 400 or x.shape[1] == 0:
            raise ValueError('Expected a nonempty B,T,400 history window')
        hidden = self.input(x)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, x):
        last = self.encode_sequence(x)[:, -1]
        return torch.cat([self.head1(last), self.head2(last)], dim=-1)

    def encode_sequence_reference(self, x):
        """Sequential test implementation, unused by forward."""
        hidden = self.input(x)
        for block in self.blocks:
            hidden = block.sequential_reference(hidden)
        return hidden
