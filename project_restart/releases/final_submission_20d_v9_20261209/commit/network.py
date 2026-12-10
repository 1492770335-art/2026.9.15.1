"""Championship V9 pure-competition-data multi-expert streaming model (400-d Dual-SpatioTemporal + 3-Scale Bars + Ring-Buffer Turbo)."""
import weakref
import numpy as np
import torch
from torch import nn
from .base import BaseModel
from .features import BookState
from .champ_modules import FactorNet, PairNet, DensePathEnsemble, VarianceRatioState, EventNetAttn
from .v6_modules import EventNetLong, VolumeClockNet
from .v7_modules import BookNetV2
from .v8_modules import FastRingPartialCurve
from .v9_modules import ScaleBarsCleanV2


class EventNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n + 4, 56), nn.LayerNorm(56), nn.SiLU())
        self.rnn = nn.GRU(56, 64, batch_first=True)
        self.current = nn.Sequential(nn.Linear(n, 64), nn.LayerNorm(64), nn.SiLU())
        self.message = nn.Linear(128, 32)
        self.head = nn.Sequential(nn.LayerNorm(192), nn.Linear(192, 112), nn.SiLU(), nn.Dropout(.16), nn.Linear(112, 3))
        self.common = nn.Sequential(nn.Linear(160, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.22), nn.Linear(64, 3))
        self.register_buffer('port', torch.zeros(4, 50))
        self.register_buffer('beta', torch.ones(50))

    def forward(self, x, events, vol):
        b, s, k, _ = events.shape
        encoded = self.encoder(events).reshape(b * s, k, -1)
        _, last = self.rnn(encoded)
        h = torch.cat((self.current(x), last[0].reshape(b, s, -1)), dim=-1)
        v = self.message(h)
        m = v.mean(1, keepdim=True)
        factors = self.port @ v
        local = self.head(torch.cat((h, m.expand_as(v), self.port.T @ factors), dim=-1)) * vol[:, :, None]
        local = local - local.mean(1, keepdim=True)
        market = self.common(torch.cat((m[:, 0], factors.flatten(1)), dim=1)) * vol.mean(1, keepdim=True)
        return local + self.beta[None, :, None] * market[:, None, :], local, market


class BookNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.current = nn.Sequential(nn.Linear(n, 144), nn.LayerNorm(144), nn.SiLU(), nn.Dropout(.12), nn.Linear(144, 96))
        self.stock = nn.Parameter(torch.zeros(50, 96))
        self.norm = nn.LayerNorm(96)
        self.attn = nn.MultiheadAttention(96, 4, dropout=.1, batch_first=True)
        self.factors = nn.Linear(96, 24)
        self.reg = nn.Sequential(nn.Linear(144, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(.15))
        self.idio = nn.Linear(96, 6)
        self.market = nn.Sequential(nn.Linear(144, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(.2), nn.Linear(64, 6))
        self.aux = nn.Linear(96, 66)
        self.register_buffer('port', torch.zeros(4, 50))
        self.register_buffer('beta', torch.ones(50))

    def forward(self, x, vol, gate):
        h = self.current(x) + self.stock
        n = self.norm(h)
        h = h + self.attn(n, n, n, need_weights=False)[0]
        z = self.factors(h)
        f = self.port @ z
        m = z.mean(1, keepdim=True)
        out = self.reg(torch.cat((h, self.port.T @ f, m.expand_as(z)), dim=2))
        a, b = self.idio(out).chunk(2, dim=-1)
        loc = (a + gate[:, None, :] * b) * vol[:, :, None]
        loc = loc - loc.mean(1, keepdim=True)
        a, b = self.market(torch.cat((m[:, 0], z.std(1, unbiased=False), f.flatten(1)), dim=1)).chunk(2, dim=-1)
        market = (a + gate * b) * vol.mean(1, keepdim=True)
        return loc + self.beta[None, :, None] * market[:, None, :], self.aux(out), loc, market


class LiveDay:
    def __init__(self):
        self.reset()

    def reset(self):
        self.book = BookState()
        self.previous = self.result = None
        self.pressure_bars = None
        self.dense_path_state = None
        self.volclock_state = None
        self.vr_state = None


class CompactEventModel(BaseModel):
    engines = weakref.WeakValueDictionary()

    def __init__(self, config):
        super().__init__(config)
        self.target = config['target']
        self.encoder = EventNet(109)
        extra_enc = max(0, int(config.get('event_seeds', 1)) - 1)
        self.more_encoders = nn.ModuleList([EventNet(109) for _ in range(extra_enc)]) if extra_enc else None
        self.phase = BookNet(config['phase_dim']) if 'phase_dim' in config else None
        extra_books = max(0, int(config.get('book_seeds', 1)) - 1)
        self.more_phase = nn.ModuleList([BookNet(config['phase_dim']) for _ in range(extra_books)]) if extra_books else None
        self.opening = None
        if config.get('opening_panel'):
            from .opening_panel import OpeningPanel
            self.opening = OpeningPanel(
                config.get('opening_seeds', 1),
                has_y2_gru=config.get('opening_y2_gru', False),
                has_tcn_dilated=config.get('opening_tcn_dilated', False),
                has_tcn32=config.get('opening_tcn32', False),
                has_lru32=config.get('opening_lru32', False),
                has_gru32=config.get('opening_gru32', False),
                has_tcn64=config.get('opening_tcn64', False),
                has_gru64=config.get('opening_gru64', False),
                stcross_seeds=config.get('stcross_seeds', 0),
                interleaved_seeds=config.get('interleaved_seeds', 0),
                pconv400_seeds=config.get('pconv400_seeds', 0),
                pgru400_seeds=config.get('pgru400_seeds', 0),
            )
        self.pressure = None
        if 'pressure_dim' in config:
            from .pressure_bars import PressureNet, ScaleNet
            self.pressure = PressureNet(config['pressure_dim'])
            extra_pr = max(0, int(config.get('pressure_seeds', 1)) - 1)
            self.more_pressure = nn.ModuleList([PressureNet(config['pressure_dim']) for _ in range(extra_pr)]) if extra_pr else None
            self.bars = ScaleNet()
            extra_br = max(0, int(config.get('bars_seeds', 1)) - 1)
            self.more_bars = nn.ModuleList([ScaleNet() for _ in range(extra_br)]) if extra_br else None
        fac_seeds = int(config.get('factor_seeds', 0))
        self.factor_nets = nn.ModuleList([FactorNet(config['phase_dim']) for _ in range(fac_seeds)]) if fac_seeds else None
        pair_seeds = int(config.get('pair_seeds', 0))
        self.pair_nets = nn.ModuleList([PairNet(config['phase_dim']) for _ in range(pair_seeds)]) if pair_seeds else None
        dp_seeds = int(config.get('dense_path_seeds', 0))
        self.dense_path = DensePathEnsemble(dp_seeds) if dp_seeds else None
        ea_seeds = int(config.get('event_attn_seeds', 0))
        self.event_attn = nn.ModuleList([EventNetAttn(109) for _ in range(ea_seeds)]) if ea_seeds else None
        el_seeds = int(config.get('event_long_seeds', 0))
        self.event_long = nn.ModuleList([EventNetLong(109) for _ in range(el_seeds)]) if el_seeds else None
        vc_seeds = int(config.get('volclock_seeds', 0))
        self.volclock_nets = nn.ModuleList([VolumeClockNet(101) for _ in range(vc_seeds)]) if vc_seeds else None
        vcl_seeds = int(config.get('volclock_long_seeds', 0))
        self.volclock_long_nets = nn.ModuleList([VolumeClockNet(101) for _ in range(vcl_seeds)]) if vcl_seeds else None
        bv2_seeds = int(config.get('bookv2_seeds', 0))
        self.bookv2_nets = nn.ModuleList([BookNetV2(config['phase_dim']) for _ in range(bv2_seeds)]) if bv2_seeds else None
        sbc_seeds = int(config.get('sbclean_seeds', 0))
        self.sbclean_nets = nn.ModuleList([ScaleBarsCleanV2() for _ in range(sbc_seeds)]) if sbc_seeds else None

        if vc_seeds or vcl_seeds:
            self.register_buffer('vc_spacing', torch.zeros(2))
            self.register_buffer('vc_floor', torch.zeros(5))
            self.register_buffer('vc_rate', torch.ones(50))
            self.register_buffer('vc_quantum_coef', torch.zeros(2))
            self.register_buffer('vc_keys0', torch.zeros(256))
            self.register_buffer('vc_values0', torch.zeros(256))
            self.register_buffer('vc_keys1', torch.zeros(256))
            self.register_buffer('vc_values1', torch.zeros(256))

        self.register_buffer('graph', torch.zeros(50, 50, dtype=torch.float64))
        self.register_buffer('relative', torch.zeros(config['dims'], 3))
        self.register_buffer('common', torch.zeros(config['dims'], 3))
        self.day = None
        self.tick = 0
        self.arrays = None
        self.executor = None
        self.partial_curve = FastRingPartialCurve()
        self.register_buffer('pc_market', torch.zeros(20, 3, dtype=torch.float64))
        self.register_buffer('pc_relative', torch.zeros(20, 3, dtype=torch.float64))
        self.register_buffer('pc_scale', torch.ones((), dtype=torch.float64))
        self.register_buffer('pc_extra_market', torch.zeros(1, 3, dtype=torch.float64))
        self.register_buffer('pc_extra_relative', torch.zeros(8, 3, dtype=torch.float64))
        if config.get('variance_cal'):
            self.register_buffer('vr_weights', torch.zeros(3, 17, dtype=torch.float64))
        if config.get('matured_skill_y3'):
            self.register_buffer('skill_weights', torch.zeros(2, 64))
        if config.get('book_cycle_targets'):
            self.register_buffer('cycle_market', torch.zeros(20, 26, 3, dtype=torch.float64))
            self.register_buffer('cycle_stocks', torch.zeros(20, 25, 3, dtype=torch.float64))
        if config.get('peer_settlement_y3'):
            self.register_buffer('settlement_maps', torch.zeros(3, 50, 50, dtype=torch.float64))
            self.register_buffer('settlement_coeff', torch.zeros(3, 2, dtype=torch.float64))
            self.register_buffer('missing_row', torch.zeros(100, dtype=torch.float16))
        if config.get('side_stage_dim'):
            from .calibrated_side import CalibratedSide, SideNet
            self.stage = CalibratedSide(config['side_stage_dim'])
            extra_side = max(0, int(config.get('side_seeds', 1)) - 1)
            self.more_side = nn.ModuleList([SideNet(config['side_stage_dim']) for _ in range(extra_side)]) if extra_side else None
            if config.get('law_active'):
                self.register_buffer('law_weights', torch.zeros(2, 100, 3))
        if config.get('tree_shape'):
            self.register_buffer('projectors', torch.zeros(2, 50, 50))
            count, depth = config['tree_shape']
            self.register_buffer('tree_features', torch.zeros(count, depth, dtype=torch.long))
            self.register_buffer('tree_borders', torch.zeros(count, depth))
            self.register_buffer('tree_leaves', torch.zeros(count, 2 ** depth, dtype=torch.float64))
            self.register_buffer('tree_scale', torch.zeros((), dtype=torch.float64))
            self.register_buffer('tree_bias', torch.zeros((), dtype=torch.float64))

    def reset(self):
        self.tick = 0
        self.partial_curve.reset()
        if self.day is not None and self.day.book.tick >= 0:
            self.day.reset()

    @torch.inference_mode()
    def predict(self, x):
        if self.day is None:
            key = self.config['weights_id'], str(x.device)
            self.day = self.engines.get(key)
            if self.day is None:
                self.day = LiveDay()
                self.engines[key] = self.day
            self.arrays = tuple(a.detach().cpu().numpy() for a in (self.graph, self.relative, self.common))
            self.partial_curve.set_weights(
                self.pc_market.detach().cpu().numpy(),
                self.pc_relative.detach().cpu().numpy(),
                float(self.pc_scale.detach().cpu().item()),
                self.pc_extra_market.detach().cpu().numpy(),
                self.pc_extra_relative.detach().cpu().numpy(),
            )
            self._has_vr = False
            if self.config.get('variance_cal'):
                self.vr_readout = self.vr_weights.detach().cpu().numpy()
                self._has_vr = bool(np.any(self.vr_readout != 0.0))
            if self.config.get('law_active'):
                self.law_readout = self.law_weights.cpu().numpy()
            self._has_skill = False
            if self.config.get('matured_skill_y3'):
                self.skill_readout = self.skill_weights.cpu().numpy()
                self._has_skill = bool(np.any(self.skill_readout != 0.0))
            self._has_trees = False
            if self.config.get('tree_shape'):
                self.tree_projects = self.projectors.cpu().numpy()
                self.tree_tables = tuple(
                    getattr(self, 'tree_' + name).cpu().numpy()
                    for name in ('features', 'borders', 'leaves', 'scale', 'bias')
                )
                self._has_trees = bool(self.tree_tables[3] != 0.0 and np.any(self.tree_tables[2] != 0.0))
        day = self.day
        if self.tick == day.book.tick:
            if not torch.equal(x, day.previous):
                if not torch.equal(torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), day.previous):
                    raise ValueError('Heads received different stock frames')
        elif self.tick == day.book.tick + 1:
            graph, relative, common = self.arrays
            raw = x.detach().cpu().numpy()
            if not np.isfinite(raw).all():
                raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
                x = torch.from_numpy(raw).to(x.device)
            from .joint_graph import JointExperts
            if self.executor is None:
                self.executor = JointExperts()
            p, feats = self.executor.features(self, day, raw, x, graph)
            avg = feats.mean(0, keepdims=True)
            correction = (feats - avg) @ relative + avg @ common
            day.base = p
            result = p + correction
            if self._has_trees:
                from .y3_trees import inputs, predict
                z = inputs(feats, p, result, self.tree_projects)
                change = predict(self.tree_tables, z)
                if self.config.get('tree_relative_only'):
                    change -= change.mean()
                result[:, 2] += change
            if self.config.get('side_stage_dim'):
                result = self.stage.refine(result, day.side_forecast, day.calibrated_open, self.tick)
                if self.config.get('law_active'):
                    from .side_law import design
                    signals = design(day.side_law, result)
                    center = signals.mean(0, keepdims=True)
                    result = result + ((signals - center) @ self.law_readout[0] + center @ self.law_readout[1])
                if self._has_skill:
                    from .matured_skill import MaturedSkill, design as skill_design
                    if self.tick == 0:
                        day.skill = MaturedSkill()
                    info = day.skill.update(raw[:, 0].astype(np.float16).astype(float) - .00136, p, day.calibrated_open, day.side_forecast)
                    rel_sk, com_sk = skill_design(*info, result[:, 2])
                    result[:, 2] += rel_sk @ self.skill_readout[0] + com_sk @ self.skill_readout[1]
                if self.config.get('book_cycle_targets'):
                    from .book_cycle import BookCycle
                    if self.tick == 0:
                        day.cycle = BookCycle(self.config['cycle_shift'], self.cycle_market.cpu().numpy(), self.cycle_stocks.cpu().numpy())
                    result += day.cycle.predict(raw, self.tick)
                if self.config.get('peer_settlement_y3'):
                    from .peer_settlement import Settlement, peer_signal
                    if self.tick == 0:
                        day.settlement = Settlement(self.config['settlement_rate'], self.settlement_coeff.cpu().numpy(), self.missing_row.cpu().numpy())
                        self.settlement_maps_np = self.settlement_maps.cpu().numpy()
                    filtered = day.settlement.update(raw, .5 * (day.calibrated_open[:, 1] + day.side_forecast[:, 1]), self.tick)
                    result[:, 2] += peer_signal(filtered[..., 0], self.settlement_maps_np)
            result = self.partial_curve.update(raw, result)
            if self._has_vr:
                if self.tick == 0:
                    day.vr_state = VarianceRatioState()
                sc, mc = day.vr_state.observe(raw)
                vr_x = day.vr_state.design_tick(result, sc, mc)
                for j in range(3):
                    result[:, j] = (result[:, j].astype(np.float64) + vr_x[j] @ self.vr_readout[j]).astype(np.float32)
            if not np.isfinite(result).all():
                result = np.nan_to_num(result, nan=0.0, posinf=0.0, neginf=0.0)
            day.previous = x
            day.result = torch.from_numpy(result).to(x.device)
        else:
            raise ValueError('Model heads are out of sequence')
        self.tick += 1
        return day.result[:, self.target:self.target + 1]
