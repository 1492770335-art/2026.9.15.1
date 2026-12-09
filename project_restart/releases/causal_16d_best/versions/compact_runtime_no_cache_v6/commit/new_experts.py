"""High-accuracy causal neural experts: EventAttnNet and stateful O(1) IntradaySeqNet."""
import torch
from torch import nn


class EventAttnNet(nn.Module):
    """Long-lag quote-event GRU with discrete f83-f99 embeddings and cross-stock attention."""

    def __init__(self, n_cont: int = 109):
        super().__init__()
        self.disc_emb = nn.Embedding(17 * 3, 4)
        self.register_buffer("disc_off", torch.arange(17, dtype=torch.long) * 3)
        self.encoder = nn.Sequential(nn.Linear(n_cont + 4, 80), nn.LayerNorm(80), nn.SiLU())
        self.rnn = nn.GRU(80, 96, batch_first=True)
        self.current = nn.Sequential(nn.Linear(n_cont + 17 * 4, 96), nn.LayerNorm(96), nn.SiLU())
        self.proj = nn.Sequential(nn.Linear(192, 128), nn.LayerNorm(128), nn.SiLU())
        self.attn_norm = nn.LayerNorm(128)
        self.attn = nn.MultiheadAttention(128, 4, dropout=0.12, batch_first=True)
        self.message = nn.Linear(128, 32)
        self.head = nn.Sequential(
            nn.LayerNorm(192), nn.Linear(192, 128), nn.SiLU(), nn.Dropout(0.18), nn.Linear(128, 3)
        )
        self.common = nn.Sequential(
            nn.Linear(160, 64), nn.LayerNorm(64), nn.SiLU(), nn.Dropout(0.24), nn.Linear(64, 3)
        )
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward(self, x, disc, events, vol):
        b, s, k, _ = events.shape
        de = self.disc_emb(disc + self.disc_off).reshape(b, s, -1)
        enc = self.encoder(events).reshape(b * s, k, -1)
        _, last = self.rnn(enc)
        h = self.proj(torch.cat((self.current(torch.cat((x, de), dim=-1)), last[0].reshape(b, s, -1)), dim=-1))
        n = self.attn_norm(h)
        h = h + self.attn(n, n, n, need_weights=False)[0]
        v = self.message(h)
        m = v.mean(1, keepdim=True)
        fac = self.port @ v
        local = self.head(torch.cat((h, m.expand_as(v), self.port.T @ fac), dim=-1)) * vol[:, :, None]
        local = local - local.mean(1, keepdim=True)
        market = self.common(torch.cat((m[:, 0], fac.flatten(1)), dim=1)) * vol.mean(1, keepdim=True)
        return local + self.beta[None, :, None] * market[:, None, :], local, market


class IntradaySeqNet(nn.Module):
    """True O(1) streaming multi-timescale recurrent cross-stock network across the full day."""

    def __init__(self, n_cont: int = 125):
        super().__init__()
        self.disc_emb = nn.Embedding(17 * 3, 3)
        self.register_buffer("disc_off", torch.arange(17, dtype=torch.long) * 3)
        self.in_proj = nn.Sequential(nn.Linear(n_cont + 17 * 3, 96), nn.LayerNorm(96), nn.SiLU(), nn.Dropout(0.10))
        self.gru_fast = nn.GRU(96, 96, batch_first=True)
        self.cs_norm = nn.LayerNorm(96)
        self.cs_attn = nn.MultiheadAttention(96, 4, dropout=0.10, batch_first=True)
        self.cs_msg = nn.Linear(96, 24)
        self.slow_in = nn.Sequential(nn.Linear(96 + 48, 96), nn.LayerNorm(96), nn.SiLU())
        self.gru_slow = nn.GRU(96, 96, batch_first=True)
        with torch.no_grad():
            self.gru_slow.bias_hh_l0[:96].fill_(1.5)
        self.mkt_gru = nn.GRU(96 + 96 + 24 * 4, 64, batch_first=True)
        self.loc_head = nn.Sequential(
            nn.LayerNorm(192), nn.Linear(192, 96), nn.SiLU(), nn.Dropout(0.15), nn.Linear(96, 4)
        )
        self.mkt_head = nn.Sequential(
            nn.LayerNorm(64), nn.Linear(64, 48), nn.SiLU(), nn.Dropout(0.18), nn.Linear(48, 4)
        )
        self.register_buffer("port", torch.zeros(4, 50))
        self.register_buffer("beta", torch.ones(50))

    def forward_chunk(self, x, disc, vol, states=None):
        """Process [B, T, 50, n_cont] chunk (or T=1 streaming step) carrying (hf, hs, hm)."""
        b, t, s, _ = x.shape
        de = self.disc_emb(disc + self.disc_off).reshape(b, t, s, -1)
        u = self.in_proj(torch.cat((x, de), dim=-1))
        hf0, hs0, hm0 = (None, None, None) if states is None else states
        u_bs = u.permute(0, 2, 1, 3).reshape(b * s, t, 96)
        hf_seq, hf_next = self.gru_fast(u_bs, hf0)
        hf = hf_seq.reshape(b, s, t, 96).permute(0, 2, 1, 3)

        hf_bt = hf.reshape(b * t, s, 96)
        n1 = self.cs_norm(hf_bt)
        mixed = hf_bt + self.cs_attn(n1, n1, n1, need_weights=False)[0]
        v = self.cs_msg(mixed)
        vm = v.mean(1, keepdim=True)
        fac = self.port @ v
        s_in = self.slow_in(torch.cat((mixed, vm.expand_as(v), self.port.T @ fac), dim=-1))
        s_in = s_in.reshape(b, t, s, 96).permute(0, 2, 1, 3).reshape(b * s, t, 96)
        hs_seq, hs_next = self.gru_slow(s_in, hs0)
        hs = hs_seq.reshape(b, s, t, 96).permute(0, 2, 1, 3)

        m_feat = torch.cat(
            (
                mixed.mean(1).reshape(b, t, 96),
                mixed.std(1, unbiased=False).reshape(b, t, 96),
                fac.flatten(1).reshape(b, t, 96),
            ),
            dim=-1,
        )
        hm_seq, hm_next = self.mkt_gru(m_feat, hm0)

        loc_raw = self.loc_head(torch.cat((mixed.reshape(b, t, s, 96), hs), dim=-1)) * vol[:, :, :, None]
        loc_raw = loc_raw - loc_raw.mean(dim=2, keepdim=True)
        mkt_raw = self.mkt_head(hm_seq) * vol.mean(dim=2, keepdim=True)
        ratio = 0.161 / 0.272
        loc_y2 = 0.65 * loc_raw[:, :, :, 2] + 0.35 * (ratio * loc_raw[:, :, :, 1] + loc_raw[:, :, :, 3])
        mkt_y2 = 0.65 * mkt_raw[:, :, 2] + 0.35 * (ratio * mkt_raw[:, :, 1] + mkt_raw[:, :, 3])
        loc = torch.stack((loc_raw[:, :, :, 0], loc_raw[:, :, :, 1], loc_y2), dim=-1)
        mkt = torch.stack((mkt_raw[:, :, 0], mkt_raw[:, :, 1], mkt_y2), dim=-1)
        tot = loc + self.beta[None, None, :, None] * mkt[:, :, None, :]
        return tot, loc, mkt, loc_raw[:, :, :, 3], mkt_raw[:, :, 3], (hf_next, hs_next, hm_next)
