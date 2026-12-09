"""JointExperts V9: runs all JointExperts networks (including BookNetV2 & ScaleBarsCleanV2)
and unpacks STCrossNet, InterleavedSTNet, PeerConvCross400, and PeerGRUCross400 from OpeningPanel."""
import math
import warnings
import numpy as np
import torch
from .features import phase_features, opening_features
from .pressure_bars import PressureBars
from .champ_modules import DensePathState
from .v6_modules import VolumeClockState


class JointExperts:
    def __init__(self):
        self.buffer = None
        self.graph = None

    def allocate(self, device, arrays):
        sizes = np.array([a.size for a in arrays])
        offsets = np.r_[0, np.cumsum((sizes + 63) // 64 * 64)]
        self.host = np.zeros(offsets[-1], dtype=np.float32)
        self.buffer = torch.empty(len(self.host), device=device, dtype=torch.float32)
        self.host_views = [self.host[i:i + a.size].reshape(a.shape) for i, a in zip(offsets, arrays)]
        self.views = [self.buffer.narrow(0, int(i), a.size).view(a.shape) for i, a in zip(offsets, arrays)]
        self.factors = self.buffer.new_tensor([.559 * np.sqrt(5), .272 * np.sqrt(20), .161 * np.sqrt(60)])

    def encode(self, model):
        use_bf16 = self.buffer.is_cuda and torch.cuda.is_bf16_supported()
        with torch.autocast(device_type='cuda', dtype=torch.bfloat16, enabled=use_bf16):
            return self._encode_impl(model).float()

    def _encode_impl(self, model):
        frame, events, vol, phase, phase_vol, gate, pressure, bars, bars_vol, meta = self.views[:10]
        p = model.encoder(frame[None], events[None], vol[None])[0][0]
        if getattr(model, 'more_encoders', None) is not None and len(model.more_encoders) > 0:
            ps = [p] + [net(frame[None], events[None], vol[None])[0][0] for net in model.more_encoders]
            p = torch.stack(ps, dim=0).mean(0)
        v = (.45 + .55 * phase_vol[None]).clamp(.55, 3)
        q = model.phase(phase[None], v, gate)[0][0]
        if getattr(model, 'more_phase', None) is not None and len(model.more_phase) > 0:
            qs = [q] + [net(phase[None], v, gate)[0][0] for net in model.more_phase]
            q = torch.stack(qs, dim=0).mean(0)
        response = model.pressure(pressure, v, gate)[0][0]
        if getattr(model, 'more_pressure', None) is not None and len(model.more_pressure) > 0:
            rs = [response] + [net(pressure, v, gate)[0][0] for net in model.more_pressure]
            response = torch.stack(rs, dim=0).mean(0)
        loc, m = model.bars(bars, bars_vol.expand(3, -1), meta)
        multiscale = ((loc + model.bars.beta * m[:, None]) * self.factors[:, None]).T
        if getattr(model, 'more_bars', None) is not None and len(model.more_bars) > 0:
            ms_l = [multiscale]
            for bnet in model.more_bars:
                bl, bm = bnet(bars, bars_vol.expand(3, -1), meta)
                ms_l.append(((bl + bnet.beta * bm[:, None]) * self.factors[:, None]).T)
            multiscale = torch.stack(ms_l, dim=0).mean(0)
        values = [p, q, response, multiscale]
        idx = 10
        if model.config.get('side_stage_dim'):
            sides, risk = self.views[idx:idx + 2]
            idx += 2
            prediction, _, logits, conditional = model.stage.side(sides[None], risk[None])
            if getattr(model, 'more_side', None) is not None and len(model.more_side) > 0:
                preds_s = [prediction[0]] + [snet(sides[None], risk[None])[0][0] for snet in model.more_side]
                values.append(torch.stack(preds_s, dim=0).mean(0))
            else:
                values.append(prediction[0])
            if model.config.get('law_active'):
                from .side_law import summaries
                values.append(summaries(logits, conditional, risk[None])[0])
        if getattr(model, 'factor_nets', None) is not None and len(model.factor_nets) > 0:
            fp = torch.stack([net(phase[None], v, gate)[0][0] for net in model.factor_nets], dim=0).mean(0)
            values.append(fp)
        if getattr(model, 'pair_nets', None) is not None and len(model.pair_nets) > 0:
            pr = torch.stack([net(phase[None], v, gate)[0][0] for net in model.pair_nets], dim=0).mean(0)
            values.append(pr)
        if getattr(model, 'dense_path', None) is not None:
            dp_in = self.views[idx]; idx += 1
            values.append(model.dense_path(dp_in[None])[0])
        if getattr(model, 'event_attn', None) is not None and len(model.event_attn) > 0:
            ea = torch.stack([net(frame[None], events[None], vol[None])[0][0] for net in model.event_attn], dim=0).mean(0)
            values.append(ea)
        if getattr(model, 'event_long', None) is not None and len(model.event_long) > 0:
            long_ev = self.views[idx]; idx += 1
            el = torch.stack([net(frame[None], long_ev[None], vol[None])[0][0] for net in model.event_long], dim=0).mean(0)
            values.append(el)
        has_vc = getattr(model, 'volclock_nets', None) is not None and len(model.volclock_nets) > 0
        has_vcl = getattr(model, 'volclock_long_nets', None) is not None and len(model.volclock_long_nets) > 0
        if has_vc and has_vcl:
            vc_xs, vc_xl, vc_v = self.views[idx:idx + 3]; idx += 3
            vv = (.45 + .55 * vc_v[None]).clamp(.55, 3)
            vc = torch.stack([net(vc_xs[None], vv, gate)[0][0] for net in model.volclock_nets], dim=0).mean(0)
            vcl = torch.stack([net(vc_xl[None], vv, gate)[0][0] for net in model.volclock_long_nets], dim=0).mean(0)
            values.extend((vc, vcl))
        elif has_vc:
            vc_x, vc_v = self.views[idx:idx + 2]; idx += 2
            vv = (.45 + .55 * vc_v[None]).clamp(.55, 3)
            vc = torch.stack([net(vc_x[None], vv, gate)[0][0] for net in model.volclock_nets], dim=0).mean(0)
            values.append(vc)

        has_bv2 = getattr(model, 'bookv2_nets', None) is not None and len(model.bookv2_nets) > 0
        has_sbc = getattr(model, 'sbclean_nets', None) is not None and len(model.sbclean_nets) > 0
        if has_bv2 or has_sbc:
            clk4 = self.views[idx]; idx += 1
            if has_bv2:
                bv2 = torch.stack([net(phase[None], v, clk4)[0][0] for net in model.bookv2_nets], dim=0).mean(0)
                values.append(bv2)
            if has_sbc:
                sbc = torch.stack([net.forward_from_live_grid(bars, bars_vol, clk4)[0][0] for net in model.sbclean_nets], dim=0).mean(0)
                values.append(sbc)
        return torch.cat(values, dim=1)

    def features(self, model, day, raw, x, peer_graph):
        t = model.tick
        event = day.book.observe(raw)
        phase = day.book.phase_inputs(raw)
        has_vc = getattr(model, 'volclock_nets', None) is not None and len(model.volclock_nets) > 0
        has_vcl = getattr(model, 'volclock_long_nets', None) is not None and len(model.volclock_long_nets) > 0
        has_bv2 = getattr(model, 'bookv2_nets', None) is not None and len(model.bookv2_nets) > 0
        has_sbc = getattr(model, 'sbclean_nets', None) is not None and len(model.sbclean_nets) > 0

        if t == 0:
            day.pressure_bars = PressureBars()
            model.opening.reset()
            if model.config.get('side_stage_dim'):
                model.stage.reset()
            if getattr(model, 'dense_path', None) is not None:
                day.dense_path_state = DensePathState()
            if has_vc or has_vcl:
                day.volclock_state = VolumeClockState(
                    model.vc_spacing.cpu().numpy(), model.vc_floor.cpu().numpy(),
                    model.vc_rate.cpu().numpy(), model.vc_quantum_coef.cpu().numpy(),
                    model.vc_keys0.cpu().numpy(), model.vc_values0.cpu().numpy(),
                    model.vc_keys1.cpu().numpy(), model.vc_values1.cpu().numpy(),
                    dual_budgets=(has_vc and has_vcl),
                )
        bars = day.pressure_bars.observe(raw, day.book)
        arrays = (*event, *phase, np.array([[np.exp(-t / 400)]], np.float32), *bars)
        if model.config.get('side_stage_dim'):
            arrays += model.stage.observe(raw)
        if getattr(model, 'dense_path', None) is not None:
            arrays += (day.dense_path_state.observe(raw),)
        if getattr(model, 'event_long', None) is not None and len(model.event_long) > 0:
            arrays += (day.book.long_events(),)
        if has_vc or has_vcl:
            arrays += day.volclock_state.observe(raw)
        if has_bv2 or has_sbc:
            ang = 2.0 * math.pi * (t / 4680.0)
            arrays += (np.array([[math.exp(-t / 400.0), t / 4680.0, math.sin(ang), math.cos(ang)]], np.float32),)

        new = self.buffer is None or self.buffer.device != x.device
        if new:
            self.allocate(x.device, arrays)
            self.graph = None
        for dest, source in zip(self.host_views, arrays):
            np.copyto(dest, source)
        self.buffer.copy_(torch.from_numpy(self.host))
        if new and x.is_cuda:
            with torch.cuda.device(x.device):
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
                    warnings.warn(f'Using eager expert evaluation: {exc}')
        if self.graph is None:
            values = self.encode(model)
        else:
            self.graph.replay()
            values = self.output
        opened_t = model.opening(x)
        n_open_total = opened_t.shape[1]
        joint = torch.cat((values, opened_t), dim=1).cpu().numpy()
        p = joint[:, :3].copy()
        own, peer = day.book.readout(p, raw, peer_graph)
        ticks = np.array([t])
        fields = [own, peer]
        for j in (3, 6, 9):
            pred = joint[:, j:j + 3].copy()
            fields.append(phase_features(pred[None], p[None], peer_graph, ticks))

        opened_all = joint[:, -n_open_total:].copy()
        n_st_ch = (
            (3 if model.opening.stcross_seeds > 0 else 0)
            + (3 if model.opening.interleaved_seeds > 0 else 0)
            + (3 if model.opening.pconv400_seeds > 0 else 0)
            + (3 if model.opening.pgru400_seeds > 0 else 0)
        )
        opened_np = opened_all[:, :n_open_total - n_st_ch] if n_st_ch > 0 else opened_all
        fields.append(opening_features(opened_np[None], peer_graph, ticks))

        col = 12
        if model.config.get('side_stage_dim'):
            day.side_forecast = joint[:, col:col + 3].copy()
            col += 3
            day.calibrated_open = model.stage.opening(opened_np[:, :8], t)
            if model.config.get('law_active'):
                day.side_law = joint[:, col:col + 40]
                col += 40
        if getattr(model, 'factor_nets', None) is not None and len(model.factor_nets) > 0:
            fac_pred = joint[:, col:col + 3].copy(); col += 3
            fields.append(phase_features(fac_pred[None], p[None], peer_graph, ticks))
        if getattr(model, 'pair_nets', None) is not None and len(model.pair_nets) > 0:
            pair_rel = joint[:, col:col + 3].copy(); col += 3
            fields.append(phase_features((pair_rel + p.mean(0, keepdims=True))[None], p[None], peer_graph, ticks))
        if getattr(model, 'dense_path', None) is not None:
            dp_feat = joint[:, col:col + 6].copy(); col += 6
            fields.append(np.concatenate((dp_feat, peer_graph @ dp_feat), axis=-1)[None].astype(np.float32))
        if getattr(model, 'event_attn', None) is not None and len(model.event_attn) > 0:
            ea_pred = joint[:, col:col + 3].copy(); col += 3
            fields.append(phase_features(ea_pred[None], p[None], peer_graph, ticks))
        if getattr(model, 'event_long', None) is not None and len(model.event_long) > 0:
            el_pred = joint[:, col:col + 3].copy(); col += 3
            fields.append(phase_features(el_pred[None], p[None], peer_graph, ticks))
        if has_vc:
            vc_pred = joint[:, col:col + 3].copy(); col += 3
            fields.append(phase_features(vc_pred[None], p[None], peer_graph, ticks))
        if has_vcl:
            vcl_pred = joint[:, col:col + 3].copy(); col += 3
            fields.append(phase_features(vcl_pred[None], p[None], peer_graph, ticks))
        if has_bv2:
            bv2_pred = joint[:, col:col + 3].copy(); col += 3
            fields.append(phase_features(bv2_pred[None], p[None], peer_graph, ticks))

        # Preserve exact V7 column order [0..351] (bv2, st, ist), then append V9 families in canonical order [pconv400, pgru400, sbclean]!
        st_off = n_open_total - n_st_ch
        if model.opening.stcross_seeds > 0:
            st_pred = opened_all[:, st_off:st_off + 3].copy(); st_off += 3
            fields.append(phase_features(st_pred[None], p[None], peer_graph, ticks))
        if model.opening.interleaved_seeds > 0:
            ist_pred = opened_all[:, st_off:st_off + 3].copy(); st_off += 3
            fields.append(phase_features(ist_pred[None], p[None], peer_graph, ticks))
        if model.opening.pconv400_seeds > 0:
            pconv_pred = opened_all[:, st_off:st_off + 3].copy(); st_off += 3
            fields.append(phase_features(pconv_pred[None], p[None], peer_graph, ticks))
        if model.opening.pgru400_seeds > 0:
            pgru_pred = opened_all[:, st_off:st_off + 3].copy(); st_off += 3
            fields.append(phase_features(pgru_pred[None], p[None], peer_graph, ticks))
        if has_sbc:
            sbc_pred = joint[:, col:col + 3].copy(); col += 3
            fields.append(phase_features(sbc_pred[None], p[None], peer_graph, ticks))
        return p, np.concatenate(fields, axis=-1)[0]
