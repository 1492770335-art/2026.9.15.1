"""OpeningPanel V9: shares 16/32/64-tick windows across Market GRUs, PeerTCN/LRU/GRU(16/32/64),
STCrossNet(100), InterleavedSTNet(100), PeerConvCross400(400), and PeerGRUCross400(400)."""
import math
import warnings
import torch
from torch import nn
from torch.nn import functional as F
from .opening_blocks import _GRU300, PeerTCN, PeerLRU, _market_frame, _normalized_frame, _push_history
from .champ_modules import PeerTCN32
from .v6_modules import PeerTCN64, PeerGRU32
from .v7_modules import STCrossNet, InterleavedSTNet
from .v9_modules import PeerConvCross400, PeerGRUCross400


def _push_history_win(self, name, x, win):
    previous = getattr(self, name)
    h = x[:, None] if previous is None else torch.cat([previous, x[:, None]], 1)
    h = h[:, -win:].detach()
    setattr(self, name, h)
    return F.pad(h, (0, 0, win - h.shape[1], 0))


class OpeningPanel(nn.Module):
    def __init__(self, seeds=1, has_y2_gru=False, has_tcn_dilated=False, has_tcn32=False,
                 has_lru32=False, has_gru32=False, has_tcn64=False, has_gru64=False,
                 stcross_seeds=0, interleaved_seeds=0, pconv400_seeds=0, pgru400_seeds=0):
        super().__init__()
        self.has_y2_gru = bool(has_y2_gru)
        self.has_tcn_dilated = bool(has_tcn_dilated)
        self.has_tcn32 = bool(has_tcn32)
        self.has_lru32 = bool(has_lru32)
        self.has_gru32 = bool(has_gru32)
        self.has_tcn64 = bool(has_tcn64)
        self.has_gru64 = bool(has_gru64)
        self.stcross_seeds = int(stcross_seeds)
        self.interleaved_seeds = int(interleaved_seeds)
        self.pconv400_seeds = int(pconv400_seeds)
        self.pgru400_seeds = int(pgru400_seeds)

        self.market = nn.ModuleList([_GRU300(128) for _ in range(4)])
        self.tcn = PeerTCN('local')
        self.lru = PeerLRU()
        self.more_market = nn.ModuleList(nn.ModuleList(_GRU300(128) for _ in range(4)) for _ in range(seeds - 1))
        self.more_tcn = nn.ModuleList(PeerTCN('local') for _ in range(seeds - 1))
        self.more_lru = nn.ModuleList(PeerLRU() for _ in range(seeds - 1))
        if self.has_y2_gru:
            self.market_y2 = nn.ModuleList([_GRU300(128) for _ in range(2)])
            self.more_market_y2 = nn.ModuleList(
                nn.ModuleList(_GRU300(128) for _ in range(2)) for _ in range(seeds - 1)
            )
        if self.has_tcn_dilated:
            self.tcn_dilated = PeerTCN('dilated')
            self.more_tcn_dilated = nn.ModuleList(PeerTCN('dilated') for _ in range(seeds - 1))
        if self.has_tcn32:
            self.tcn32 = PeerTCN32()
            self.more_tcn32 = nn.ModuleList(PeerTCN32() for _ in range(seeds - 1))
        if self.has_lru32:
            self.lru32 = PeerLRU()
            self.more_lru32 = nn.ModuleList(PeerLRU() for _ in range(seeds - 1))
        if self.has_gru32:
            self.gru32 = PeerGRU32(128)
            self.more_gru32 = nn.ModuleList(PeerGRU32(128) for _ in range(seeds - 1))
        if self.has_tcn64:
            self.tcn64 = PeerTCN64()
            self.more_tcn64 = nn.ModuleList(PeerTCN64() for _ in range(seeds - 1))
        if self.has_gru64:
            self.gru64 = PeerGRU32(128)
            self.more_gru64 = nn.ModuleList(PeerGRU32(128) for _ in range(seeds - 1))
        if self.stcross_seeds > 0:
            self.stcross_nets = nn.ModuleList([STCrossNet(100) for _ in range(self.stcross_seeds)])
        if self.interleaved_seeds > 0:
            self.interleaved_nets = nn.ModuleList([InterleavedSTNet(100, 64) for _ in range(self.interleaved_seeds)])
        if self.pconv400_seeds > 0:
            self.pconv400_nets = nn.ModuleList([PeerConvCross400() for _ in range(self.pconv400_seeds)])
        if self.pgru400_seeds > 0:
            self.pgru400_nets = nn.ModuleList([PeerGRUCross400() for _ in range(self.pgru400_seeds)])

        self.register_buffer('norm_mu', torch.zeros(83))
        self.register_buffer('norm_sd', torch.ones(83))
        self.register_buffer('scale_reference', torch.ones(()))
        self.register_buffer('peer_graph', torch.zeros(50, 50))
        self.window = 16
        if (self.has_tcn64 or self.has_gru64 or self.stcross_seeds > 0 or self.interleaved_seeds > 0
                or self.pconv400_seeds > 0 or self.pgru400_seeds > 0):
            self.peer_window = 64
        elif self.has_tcn32 or self.has_lru32 or self.has_gru32:
            self.peer_window = 32
        else:
            self.peer_window = 16
        self.captured = None
        self.capture_disabled = False
        self.reset()

    def reset(self):
        self.tick = 0
        self.norm_mean = self.norm_var = None
        self.raw_history = self.normalized_history = self.peer_history = None
        self.scale_state = None

    def forward(self, x):
        t = self.tick
        self.tick += 1
        z = _normalized_frame(self, x)
        m = _market_frame(z)
        raw = _push_history(self, 'raw_history', _market_frame(x))
        norm = _push_history(self, 'normalized_history', m)
        peers = (self.peer_graph @ z - z.mean(0, keepdim=True)).to(torch.float16).float()
        hist = _push_history_win(self, 'peer_history', torch.cat((m, peers), -1), self.peer_window)
        r = x[:, 0].to(torch.float16).double()
        if self.scale_state is None:
            self.scale_state = self.scale_reference.double().square().expand(50).clone()
        self.scale_state += (2. / 65.) * (r.square() - self.scale_state)
        sd = (self.scale_state.sqrt() / self.scale_reference).clamp(.5, 2.).float()[:, None]

        has_st = (self.stcross_seeds > 0 or self.interleaved_seeds > 0
                  or self.pconv400_seeds > 0 or self.pgru400_seeds > 0)
        if has_st:
            ang = 2.0 * math.pi * (t / 4680.0)
            clock_t = x.new_tensor([[math.exp(-t / 400.0), t / 4680.0, math.sin(ang), math.cos(ang)]], dtype=torch.float32)
            inputs = (raw, norm, hist, sd[:, 0][None], clock_t)
        else:
            inputs = (raw, norm, hist)

        if self.more_market and x.is_cuda and not self.training and not self.capture_disabled:
            values = self.run_captured(inputs)
        else:
            values = self.encode(*inputs)

        parts = [values[:, :4], values[:, 4:8] * sd]
        col = 8
        if self.has_y2_gru:
            parts.append(values[:, col:col + 2]); col += 2
        if self.has_tcn_dilated:
            parts.append(values[:, col:col + 2] * sd); col += 2
        if self.has_tcn32:
            parts.append(values[:, col:col + 2] * sd); col += 2
        if self.has_lru32:
            parts.append(values[:, col:col + 2] * sd); col += 2
        if self.has_gru32:
            parts.append(values[:, col:col + 2] * sd); col += 2
        if self.has_tcn64:
            parts.append(values[:, col:col + 2] * sd); col += 2
        if self.has_gru64:
            parts.append(values[:, col:col + 2] * sd); col += 2
        if self.stcross_seeds > 0:
            parts.append(values[:, col:col + 3]); col += 3
        if self.interleaved_seeds > 0:
            parts.append(values[:, col:col + 3]); col += 3
        if self.pconv400_seeds > 0:
            parts.append(values[:, col:col + 3]); col += 3
        if self.pgru400_seeds > 0:
            parts.append(values[:, col:col + 3]); col += 3
        return torch.cat(parts, 1)

    def run_captured(self, inputs):
        if self.captured is None or self.captured[0][0].device != inputs[0].device:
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
            self.captured = buffers, graph, output
        buffers, graph, output = self.captured
        for dest, source in zip(buffers, inputs):
            dest.copy_(source)
        graph.replay()
        return output

    def encode(self, raw, norm, hist, vol_1d=None, clock_t=None):
        use_bf16 = raw.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
            return self._encode_impl(raw, norm, hist, vol_1d, clock_t).float()

    def _encode_impl(self, raw, norm, hist, vol_1d=None, clock_t=None):
        hist16 = hist[:, -16:] if self.peer_window > 16 else hist
        hist32 = hist[:, -32:] if self.peer_window > 32 else hist
        panels = (raw, raw, norm, norm)
        main = torch.cat([net(panel) for net, panel in zip(self.market, panels)], 1)
        tcn, lru = self.tcn(hist16), self.lru(hist16)
        if self.more_market:
            market = [torch.cat([net(panel) for net, panel in zip(members, panels)], 1) for members in self.more_market]
            main = torch.stack([main, *market]).mean(0)
            tcn = torch.stack([tcn, *[net(hist16) for net in self.more_tcn]]).mean(0)
            lru = torch.stack([lru, *[net(hist16) for net in self.more_lru]]).mean(0)
        outs = [main, tcn, lru]
        if self.has_y2_gru:
            y2_panels = (raw, norm)
            y2_main = torch.cat([net(panel) for net, panel in zip(self.market_y2, y2_panels)], 1)
            if self.more_market_y2:
                y2_more = [
                    torch.cat([net(panel) for net, panel in zip(members, y2_panels)], 1)
                    for members in self.more_market_y2
                ]
                y2_main = torch.stack([y2_main, *y2_more]).mean(0)
            outs.append(y2_main)
        if self.has_tcn_dilated:
            td = self.tcn_dilated(hist16)
            if self.more_tcn_dilated:
                td = torch.stack([td, *[net(hist16) for net in self.more_tcn_dilated]]).mean(0)
            outs.append(td)
        if self.has_tcn32:
            t32 = self.tcn32(hist32)
            if self.more_tcn32:
                t32 = torch.stack([t32, *[net(hist32) for net in self.more_tcn32]]).mean(0)
            outs.append(t32)
        if self.has_lru32:
            l32 = self.lru32(hist32)
            if self.more_lru32:
                l32 = torch.stack([l32, *[net(hist32) for net in self.more_lru32]]).mean(0)
            outs.append(l32)
        if self.has_gru32:
            g32 = self.gru32(hist32)
            if self.more_gru32:
                g32 = torch.stack([g32, *[net(hist32) for net in self.more_gru32]]).mean(0)
            outs.append(g32)
        if self.has_tcn64:
            t64 = self.tcn64(hist)
            if self.more_tcn64:
                t64 = torch.stack([t64, *[net(hist) for net in self.more_tcn64]]).mean(0)
            outs.append(t64)
        if self.has_gru64:
            g64 = self.gru64(hist)
            if self.more_gru64:
                g64 = torch.stack([g64, *[net(hist) for net in self.more_gru64]]).mean(0)
            outs.append(g64)
        if self.stcross_seeds > 0:
            z_hist = hist[:, :, :100][None]
            st = torch.stack([net(z_hist, vol_1d, clock_t)[0][0] for net in self.stcross_nets], dim=0).mean(0)
            outs.append(st)
        if self.interleaved_seeds > 0:
            z_hist = hist[:, :, :100][None]
            ist = torch.stack([net(z_hist, vol_1d, clock_t)[0][0] for net in self.interleaved_nets], dim=0).mean(0)
            outs.append(ist)
        if self.pconv400_seeds > 0 or self.pgru400_seeds > 0:
            op_hist = torch.cat((hist[:, :, :100], hist[:, :, 300:]), dim=-1)[None]
            mk_hist = hist[0:1, :, 100:300]
            if self.pconv400_seeds > 0:
                pconv = torch.stack([net(op_hist, mk_hist, vol_1d, clock_t)[0][0] for net in self.pconv400_nets], dim=0).mean(0)
                outs.append(pconv)
            if self.pgru400_seeds > 0:
                pgru = torch.stack([net(op_hist, mk_hist, vol_1d, clock_t)[0][0] for net in self.pgru400_nets], dim=0).mean(0)
                outs.append(pgru)
        return torch.cat(outs, 1)
