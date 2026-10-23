"""Light 5-output heads trained on **cached pooled SSL features** (src/features.py).

No SSL forward at train time → seconds/epoch even with MERT/ensemble (docs/PROGRESS.md
"feature cache breakthrough"). Input is per-layer mean⊕std pooled features
(B, n_layers, 2H). A learnable softmax over layers collapses each backbone to a vector;
an MLP makes a per-backbone embedding. **Multiple speech backbones** (e.g. XLS-R + WavLM)
are fused by averaging their embeddings — heterogeneity helps unseen generalisation.
A separate music tower (MERT) drives MUSIC_FAKE. Same OC-Softmax / BCE heads as model.py.

Contract matches model.py (targets dict with masks; forward -> {5 probs, loss, emb}).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .model import OCSoftmax, BCEHead, _masked, DeepvoiceMultiTask


class _LayerTower(nn.Module):
    """(B, n_layers, F) -> (B, hid) via learnable layer softmax + MLP (+ dropout)."""

    def __init__(self, n_layers: int, in_dim: int, hid: int = 256, p: float = 0.3):
        super().__init__()
        self.lw = nn.Parameter(torch.ones(n_layers) / n_layers)
        self.mlp = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(p),
                                 nn.Linear(in_dim, hid), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hid, hid))

    def forward(self, feat):  # feat: (B, n_layers, in_dim)
        w = torch.softmax(self.lw, dim=0).view(1, -1, 1)
        return self.mlp((feat * w).sum(1))  # (B, hid)


class FastMultiTask(nn.Module):
    """speech_specs: list of (n_layers, in_dim) for each speech backbone (fused by mean).
    music_spec: optional (n_layers, in_dim) for the music backbone (MERT)."""

    LOSS_W = DeepvoiceMultiTask.LOSS_W

    def __init__(self, speech_specs, hid: int = 256, music_spec=None, dropout: float = 0.3):
        super().__init__()
        if isinstance(speech_specs[0], int):  # allow a single (n_layers, dim)
            speech_specs = [tuple(speech_specs)]
        self.sp_towers = nn.ModuleList([_LayerTower(n, d, hid, dropout) for n, d in speech_specs])
        self.voice_fake = OCSoftmax(hid)
        self.file_fake = OCSoftmax(hid)
        self.voice_present = BCEHead(hid)
        self.music_present = BCEHead(hid)
        self.has_music_branch = music_spec is not None
        if self.has_music_branch:
            self.music = _LayerTower(music_spec[0], music_spec[1], hid, dropout)
        self.music_fake = OCSoftmax(hid)

    def _speech_emb(self, sp_feats):
        if torch.is_tensor(sp_feats):
            sp_feats = [sp_feats]
        embs = [tower(f) for tower, f in zip(self.sp_towers, sp_feats)]
        return torch.stack(embs, 0).mean(0)  # fuse backbones by mean

    def forward(self, sp_feats, mu_feat=None, targets=None):
        emb = self._speech_emb(sp_feats)
        m_emb = self.music(mu_feat) if (self.has_music_branch and mu_feat is not None) else emb
        out = {
            "file_fake": self.file_fake.fake_prob(emb),
            "voice_fake": self.voice_fake.fake_prob(emb),
            "music_fake": self.music_fake.fake_prob(m_emb),
            "voice_present": self.voice_present.prob(emb),
            "music_present": self.music_present.prob(emb),
            "emb": emb, "loss": None,
        }
        if targets is not None:
            L = self.LOSS_W
            loss = L["file_fake"] * self.file_fake.loss(emb, targets["file_fake"])
            loss = loss + L["voice_fake"] * _masked(self.voice_fake.loss, emb, targets["voice_fake"], targets.get("voice_fake_mask"))
            loss = loss + L["music_fake"] * _masked(self.music_fake.loss, m_emb, targets["music_fake"], targets.get("music_fake_mask"))
            loss = loss + L["voice_present"] * self.voice_present.loss(emb, targets["voice_present"])
            loss = loss + L["music_present"] * self.music_present.loss(emb, targets["music_present"])
            out["loss"] = loss
        return out

    @torch.no_grad()
    def predict(self, sp_feats, mu_feat=None):
        o = self.forward(sp_feats, mu_feat)
        return {k: o[k] for k in ("file_fake", "voice_fake", "music_fake", "voice_present", "music_present")}


if __name__ == "__main__":  # offline smoke test: 2 speech backbones + music
    torch.manual_seed(0)
    B = 8
    m = FastMultiTask(speech_specs=[(25, 2048), (13, 1536)], hid=128, music_spec=(13, 1536))
    sp = [torch.randn(B, 25, 2048), torch.randn(B, 13, 1536)]
    mu = torch.randn(B, 13, 1536)
    tg = {"file_fake": torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]),
          "voice_fake": torch.tensor([0, 1, 0, 0, 1, 1, 0, 0]),
          "voice_fake_mask": torch.tensor([1, 1, 1, 0, 1, 1, 0, 0]).bool(),
          "music_fake": torch.tensor([0, 0, 1, 1, 0, 0, 1, 1]),
          "music_fake_mask": torch.tensor([0, 0, 1, 1, 0, 1, 1, 1]).bool(),
          "voice_present": torch.tensor([1, 1, 1, 0, 1, 1, 0, 0]),
          "music_present": torch.tensor([0, 0, 1, 1, 0, 1, 1, 1])}
    out = m(sp, mu, tg)
    for k in ("file_fake", "voice_fake", "music_fake", "voice_present", "music_present"):
        assert out[k].shape == (B,) and 0 <= float(out[k].min()) and float(out[k].max()) <= 1
    out["loss"].backward()
    print("FastMultiTask(2 speech + music) OK | loss", round(float(out["loss"]), 4),
          "| params", sum(p.numel() for p in m.parameters()) // 1000, "K")
