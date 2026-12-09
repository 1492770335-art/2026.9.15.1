"""Competition-only multi-expert causal model with unified state_dict weights."""
import weakref
import numpy as np
import torch
from torch import nn
from .base import BaseModel
from .features import BookState, phase_features, opening_features
from .partial_curve import PartialCurve


class EventNet(nn.Module):
    def __init__(self, n):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(n + 4, 56), nn.LayerNorm(56), nn.SiLU())
        self.rnn = nn.GRU(56, 64, batch_first=True)
        self.current = nn.Sequential(nn.Linear(n, 64), nn.LayerNorm(64), nn.SiLU())
        self.message = nn.Linear(128, 32)
        self.head = nn.Sequential(
            nn.LayerNorm(192), nn.Linear(192, 112), nn.SiLU(), nn.Dropout(0.16), nn.Linear(112, 3)
        )
        self.common = nn.Sequential(
            nn.Linear(160, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.22), nn.Linear(64, 3)
        )
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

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
        self.current = nn.Sequential(
            nn.Linear(n, 144), nn.LayerNorm(144), nn.SiLU(), nn.Dropout(0.12), nn.Linear(144, 96)
        )
        self.stock = nn.Parameter(torch.zeros(50, 96))
        self.norm = nn.LayerNorm(96)
        self.attn = nn.MultiheadAttention(96, 4, dropout=0.1, batch_first=True)
        self.factors = nn.Linear(96, 24)
        self.reg = nn.Sequential(nn.Linear(144, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.15))
        self.idio = nn.Linear(96, 6)
        self.market = nn.Sequential(
            nn.Linear(144, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.2), nn.Linear(64, 6)
        )
        self.aux = nn.Linear(96, 66)
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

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
        self.partial_curve = PartialCurve()
        self.reset()

    def reset(self):
        self.book = BookState()
        self.partial_curve.reset()
        self.previous = None
        self.result = None
        self.pressure_bars = None
        self.skill = None
        self.cycle = None
        self.settlement = None
        self.settlement_maps = None
        self.side_forecast = None
        self.calibrated_open = None
        self.side_law = None


def _same_frame(x, previous):
    if torch.equal(x, previous):
        return True
    if x.shape != previous.shape:
        return False
    return bool(torch.all((x == previous) | (torch.isnan(x) & torch.isnan(previous))))


class CompactEventModel(BaseModel):
    engines = weakref.WeakValueDictionary()

    def __init__(self, config):
        super().__init__(config)
        self.target = config["target"]
        self.encoder = EventNet(109)
        self.phase = BookNet(config["phase_dim"]) if "phase_dim" in config else None
        self.opening = None
        if config.get("opening_panel"):
            from .opening_panel import OpeningPanel
            self.opening = OpeningPanel(config.get("opening_seeds", 1))
        self.pressure = None
        self.bars = None
        if "pressure_dim" in config:
            from .pressure_bars import PressureNet, ScaleNet
            self.pressure = PressureNet(config["pressure_dim"])
            self.bars = ScaleNet()

        self.register_buffer("graph", torch.zeros(50, 50, dtype=torch.float64))
        self.register_buffer("relative", torch.zeros(config["dims"], 3))
        self.register_buffer("common", torch.zeros(config["dims"], 3))

        if config.get("tree_shape"):
            count, depth = config["tree_shape"]
            self.register_buffer("projectors", torch.zeros(2, 50, 50))
            self.register_buffer("tree_features", torch.zeros(count, depth, dtype=torch.long))
            self.register_buffer("tree_borders", torch.zeros(count, depth))
            self.register_buffer("tree_leaves", torch.zeros(count, 2 ** depth, dtype=torch.float64))
            self.register_buffer("tree_scale", torch.zeros((), dtype=torch.float64))
            self.register_buffer("tree_bias", torch.zeros((), dtype=torch.float64))

        if config.get("side_stage_dim"):
            from .calibrated_side import CalibratedSide
            self.stage = CalibratedSide(config["side_stage_dim"])
            if config.get("law_active"):
                self.register_buffer("law_weights", torch.zeros(2, 100, 3))
            if config.get("matured_skill_y3"):
                self.register_buffer("skill_weights", torch.zeros(2, 64))
            if config.get("book_cycle_targets"):
                self.register_buffer("cycle_market", torch.zeros(20, 26, 3, dtype=torch.float64))
                self.register_buffer("cycle_stocks", torch.zeros(20, 25, 3, dtype=torch.float64))
            if config.get("peer_settlement_y3"):
                self.register_buffer("settlement_maps", torch.zeros(3, 50, 50, dtype=torch.float64))
                self.register_buffer("settlement_coeff", torch.zeros(3, 2, dtype=torch.float64))
                self.register_buffer("missing_row", torch.zeros(100, dtype=torch.float16))

        # Causal partial-curve readout stored directly inside Model_*.pth state_dict
        self.register_buffer("pc_market", torch.zeros(20, 3, dtype=torch.float64))
        self.register_buffer("pc_relative", torch.zeros(20, 3, dtype=torch.float64))
        self.register_buffer("pc_partial_scale", torch.ones((), dtype=torch.float64))
        self.register_buffer("pc_extra_market", torch.zeros(1, 3, dtype=torch.float64))
        self.register_buffer("pc_extra_relative", torch.zeros(7, 3, dtype=torch.float64))

        self.day = None
        self.tick = 0
        self.arrays = None
        self.pc_arrays = None
        self.executor = None

    def reset(self):
        self.tick = 0
        if self.day is not None and self.day.book.tick >= 0:
            self.day.reset()

    def _fields(self, raw, x, day, graph):
        frame, events, vol = day.book.observe(raw)
        args = [torch.from_numpy(a).unsqueeze(0).to(x.device) for a in (frame, events, vol)]
        p = self.encoder(*args)[0][0].cpu().numpy()
        own, peer = day.book.readout(p, raw, graph)
        feats = np.concatenate((own, peer), axis=-1)[0]
        if self.phase is not None:
            panel, vol = day.book.phase_inputs(raw)
            gate = torch.tensor([[np.exp(-self.tick / 400.0)]], dtype=torch.float32, device=x.device)
            phase_vol = (0.45 + 0.55 * torch.from_numpy(vol[None]).to(x.device)).clamp(0.55, 3.0)
            q = self.phase(torch.from_numpy(panel[None]).to(x.device), phase_vol, gate)[0][0].cpu().numpy()
            extra = phase_features(q[None], p[None], graph, np.array([self.tick]))
            feats = np.concatenate((feats, extra[0]), axis=1)
            if self.pressure is not None:
                from .pressure_bars import PressureBars, forecasts
                if day.pressure_bars is None:
                    day.pressure_bars = PressureBars()
                group = forecasts(self.pressure, self.bars, day.pressure_bars, raw, day.book, phase_vol, gate)
                fields = [phase_features(value[None], p[None], graph, np.array([self.tick]))[0] for value in group]
                feats = np.concatenate((feats, *fields), axis=1)
        if self.opening is not None:
            if self.tick == 0:
                self.opening.reset()
            opened = self.opening(x).cpu().numpy()
            feats = np.concatenate(
                (feats, opening_features(opened[None], graph, np.array([self.tick]))[0]), axis=1
            )
        return p, feats

    def _ensure_cached_arrays(self):
        if self.arrays is not None:
            return
        self.arrays = tuple(a.detach().cpu().numpy() for a in (self.graph, self.relative, self.common))
        self.pc_arrays = (
            self.pc_market.detach().cpu().numpy(),
            self.pc_relative.detach().cpu().numpy(),
            float(self.pc_partial_scale.detach().cpu().item()),
            self.pc_extra_market.detach().cpu().numpy(),
            self.pc_extra_relative.detach().cpu().numpy(),
        )
        if self.config.get("law_active"):
            self.law_readout = self.law_weights.detach().cpu().numpy()
        if self.config.get("matured_skill_y3"):
            self.skill_readout = self.skill_weights.detach().cpu().numpy()
        if self.config.get("tree_shape"):
            self.tree_projects = self.projectors.detach().cpu().numpy()
            self.tree_tables = tuple(
                getattr(self, "tree_" + name).detach().cpu().numpy()
                for name in ("features", "borders", "leaves", "scale", "bias")
            )

    @torch.inference_mode()
    def predict(self, x):
        if self.day is None:
            key = self.config["weights_id"], str(x.device)
            self.day = self.engines.get(key)
            if self.day is None:
                self.day = LiveDay()
                self.engines[key] = self.day
            self._ensure_cached_arrays()
        day = self.day
        if self.tick == day.book.tick:
            if not _same_frame(x, day.previous):
                raise ValueError("Heads received different stock frames")
        elif self.tick == day.book.tick + 1:
            graph, relative, common = self.arrays
            raw = x.detach().cpu().numpy()
            if self.config.get("joint_graph"):
                from .joint_graph import JointExperts
                if self.executor is None:
                    self.executor = JointExperts()
                p, feats = self.executor.features(self, day, raw, x, graph)
            else:
                p, feats = self._fields(raw, x, day, graph)
            avg = feats.mean(0, keepdims=True)
            correction = (feats - avg) @ relative + avg @ common
            result = p + correction
            if self.config.get("tree_shape"):
                from .y3_trees import inputs, predict
                z = inputs(feats, p, result, self.tree_projects)
                change = predict(self.tree_tables, z)
                if self.config.get("tree_relative_only"):
                    change -= change.mean()
                result[:, 2] += change
            if self.config.get("side_stage_dim"):
                result = self.stage.refine(result, day.side_forecast, day.calibrated_open, self.tick)
                if self.config.get("law_active"):
                    from .side_law import design
                    signals = design(day.side_law, result)
                    center = signals.mean(0, keepdims=True)
                    result = result + ((signals - center) @ self.law_readout[0] + center @ self.law_readout[1])
                if self.config.get("matured_skill_y3"):
                    from .matured_skill import MaturedSkill, design as skill_design
                    if self.tick == 0:
                        day.skill = MaturedSkill()
                    info = day.skill.update(
                        raw[:, 0].astype(np.float16).astype(float) - 0.00136,
                        p,
                        day.calibrated_open,
                        day.side_forecast,
                    )
                    rel_s, com_s = skill_design(*info, result[:, 2])
                    result[:, 2] += rel_s @ self.skill_readout[0] + com_s @ self.skill_readout[1]
                if self.config.get("book_cycle_targets"):
                    from .book_cycle import BookCycle
                    if self.tick == 0:
                        day.cycle = BookCycle(
                            self.config["cycle_shift"],
                            self.cycle_market.detach().cpu().numpy(),
                            self.cycle_stocks.detach().cpu().numpy(),
                        )
                    result += day.cycle.predict(raw, self.tick)
                if self.config.get("peer_settlement_y3"):
                    from .peer_settlement import Settlement, peer_signal
                    if self.tick == 0:
                        day.settlement = Settlement(
                            self.config["settlement_rate"],
                            self.settlement_coeff.detach().cpu().numpy(),
                            self.missing_row.detach().cpu().numpy(),
                        )
                        day.settlement_maps = self.settlement_maps.detach().cpu().numpy()
                    q = 0.5 * (day.calibrated_open[:, 1] + day.side_forecast[:, 1])
                    filtered = day.settlement.update(raw, q, self.tick)
                    result[:, 2] += peer_signal(filtered[..., 0], day.settlement_maps)
            result = day.partial_curve.update(raw, result, *self.pc_arrays)
            day.result = torch.from_numpy(result).to(x.device)
            day.previous = x.detach().clone()
        else:
            raise ValueError("Forecast heads are out of step")
        self.tick += 1
        return day.result[:, self.target : self.target + 1]
