"""Run all multi-seed compact experts (including stateful IntradaySeqNet) in a single CUDA Graph."""
import warnings
import numpy as np
import torch
from .features import phase_features, opening_features
from .pressure_bars import PressureBars
from .side_law import summaries as side_law_summaries


class JointExperts:
    def __init__(self):
        self.buffer = None
        self.disc_buf = None
        self.graph = None
        self.seq_states = None

    def allocate(self, device, arrays, n_seq_seeds: int):
        sizes = np.array([a.size for a in arrays])
        offsets = np.r_[0, np.cumsum((sizes + 63) // 64 * 64)]
        self.host = np.zeros(offsets[-1], dtype=np.float32)
        with torch.inference_mode(False), torch.no_grad():
            self.buffer = torch.empty(len(self.host), device=device, dtype=torch.float32)
            self.host_views = [self.host[i : i + a.size].reshape(a.shape) for i, a in zip(offsets, arrays)]
            self.views = [self.buffer.narrow(0, int(i), a.size).view(a.shape) for i, a in zip(offsets, arrays)]
            self.disc_buf = torch.zeros((1, 50, 17), device=device, dtype=torch.long)
            self.factors = self.buffer.new_tensor([0.559 * np.sqrt(5), 0.272 * np.sqrt(20), 0.161 * np.sqrt(60)])
            self.seq_states = [
                (
                    torch.zeros((1, 50, 96), device=device, dtype=torch.float32),
                    torch.zeros((1, 50, 96), device=device, dtype=torch.float32),
                    torch.zeros((1, 1, 64), device=device, dtype=torch.float32),
                )
                for _ in range(n_seq_seeds)
            ]

    def reset_states(self):
        if self.seq_states is not None:
            with torch.no_grad():
                for hf, hs, hm in self.seq_states:
                    hf.zero_()
                    hs.zero_()
                    hm.zero_()

    def _avg_scale(self, nets, bars, bars_vol, meta):
        out = None
        bv = bars_vol.expand(3, -1)
        for net in nets:
            loc, m = net(bars, bv, meta)
            ms = ((loc + net.beta * m[:, None]) * self.factors[:, None]).T
            out = ms if out is None else (out + ms)
        return out / len(nets)

    def encode(self, model):
        frame, events, vol, long_events, phase, phase_vol, gate, pressure, bars, bars_vol, meta, seq_x, seq_v = self.views[:13]
        f1, ev1, v1, lev1 = frame[None], events[None], vol[None], long_events[None]
        # 1. EventNet (multi-seed average)
        p = sum(net(f1, ev1, v1)[0][0] for net in model.encoders) / len(model.encoders)
        # 2. BookNet (multi-seed average)
        pv = (0.45 + 0.55 * phase_vol[None]).clamp(0.55, 3.0)
        q = sum(net(phase[None], pv, gate)[0][0] for net in model.phases) / len(model.phases)
        # 3. PressureNet (multi-seed average)
        response = sum(net(pressure, pv, gate)[0][0] for net in model.pressures) / len(model.pressures)
        # 4. ScaleNet (multi-seed average)
        multiscale = self._avg_scale(model.bar_nets, bars, bars_vol, meta)
        # 5. EventAttnNet (multi-seed average)
        ea = sum(net(f1, self.disc_buf, lev1, v1)[0][0] for net in model.event_attns) / len(model.event_attns)
        # 6. IntradaySeqNet (stateful O(1) multi-seed average; states updated in-place inside CUDA Graph!)
        sx = seq_x[None, None]
        sd = self.disc_buf[:, None]
        sv = seq_v[None, None]
        sq = None
        for idx, net in enumerate(model.intraday_seqs):
            hf, hs, hm = self.seq_states[idx]
            pt, _, _, _, _, (nf, ns, nm) = net.forward_chunk(sx, sd, sv, (hf, hs, hm))
            hf.copy_(nf)
            hs.copy_(ns)
            hm.copy_(nm)
            sq = pt[0, 0] if sq is None else (sq + pt[0, 0])
        sq = sq / len(model.intraday_seqs)

        values = [p, q, response, multiscale, ea, sq]
        # 7. SideNet (multi-seed average for prediction + side_law summaries)
        if model.config.get("side_stage_dim"):
            sides, risk = self.views[13:15]
            s_in, r_in = sides[None], risk[None]
            side_nets = [model.stage.side, *model.more_sides]
            side_p = None
            side_law = None
            want_law = bool(model.config.get("law_active"))
            for snet in side_nets:
                pred_s, _, logits, cond = snet(s_in, r_in)
                side_p = pred_s[0] if side_p is None else (side_p + pred_s[0])
                if want_law:
                    sl = side_law_summaries(logits, cond, r_in)[0]
                    side_law = sl if side_law is None else (side_law + sl)
            values.append(side_p / len(side_nets))
            if want_law:
                values.append(side_law / len(side_nets))
        return torch.cat(values, dim=1)

    def features(self, model, day, raw, x, peer_graph):
        t = model.tick
        frame, events, vol, long_events, disc = day.book.observe(raw)
        phase_in, phase_vol = day.book.phase_inputs(raw)
        seq_x, seq_v = day.book.seq_inputs(raw)
        if t == 0:
            day.pressure_bars = PressureBars()
            model.opening.reset()
            if model.config.get("side_stage_dim"):
                model.stage.reset()
            self.reset_states()
        bars = day.pressure_bars.observe(raw, day.book)
        arrays = (
            frame,
            events,
            vol,
            long_events,
            phase_in,
            phase_vol,
            np.array([[np.exp(-t / 400.0)]], np.float32),
            *bars,
            seq_x,
            seq_v,
        )
        if model.config.get("side_stage_dim"):
            arrays += model.stage.observe(raw)
        new = self.buffer is None or self.buffer.device != x.device
        if new:
            self.allocate(x.device, arrays, len(model.intraday_seqs))
            self.graph = None
        for dest, source in zip(self.host_views, arrays):
            np.copyto(dest, source)
        self.buffer.copy_(torch.from_numpy(self.host))
        self.disc_buf.copy_(torch.from_numpy(disc[None]))

        if new and x.is_cuda:
            with torch.cuda.device(x.device):
                # Capture CUDA Graph on scratch warmup, then zero recurrent states before real tick 0 replay!
                stream = torch.cuda.Stream()
                current = torch.cuda.current_stream()
                stream.wait_stream(current)
                with torch.cuda.stream(stream):
                    self.encode(model)
                current.wait_stream(stream)
                try:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        self.output = self.encode(model)
                    self.graph = graph
                except RuntimeError as exc:
                    warnings.warn(f"Using eager expert evaluation: {exc}")
            # Crucial: reset recurrent states polluted by warmup/capture before replaying tick 0!
            self.reset_states()

        if self.graph is None:
            values = self.encode(model)
        else:
            self.graph.replay()
            values = self.output

        joint = torch.cat((values, model.opening(x)), dim=1).cpu().numpy()
        # Layout of joint:
        # 0:3 EventNet, 3:6 BookNet, 6:9 PressureNet, 9:12 ScaleNet, 12:15 EventAttnNet, 15:18 IntradaySeqNet,
        # 18:21 SideNet, 21:61 side_law (40 dims), -8: OpeningPanel (8 dims)
        p = joint[:, :3].copy()
        own, peer = day.book.readout(p, raw, peer_graph)
        ticks = np.array([t])
        fields = [own, peer]
        for j in (3, 6, 9, 12, 15, 18):
            pred = joint[:, j : j + 3].copy()
            fields.append(phase_features(pred[None], p[None], peer_graph, ticks))
        fields.append(opening_features(joint[:, -8:].copy()[None], peer_graph, ticks))
        if model.config.get("side_stage_dim"):
            day.side_forecast = joint[:, 18:21].copy()
            day.calibrated_open = model.stage.opening(joint[:, -8:], t)
            if model.config.get("law_active"):
                day.side_law = joint[:, 21:61]
        return p, np.concatenate(fields, axis=-1)[0]
