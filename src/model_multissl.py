"""Multi-SSL ensemble detector on **cached frozen features** (src/features_multissl.py).

Extends model_fast.FastMultiTask with a *heterogeneous* speech front-end that fuses
**three** speech backbones instead of two, and supports **concat** fusion in addition
to the existing mean fusion:

  XLS-R-300m  (facebook/wav2vec2-xls-r-300m)  — multilingual SSL, strong on speech content
  WavLM-base-plus (microsoft/wavlm-base-plus) — artefact-sensitive SSL
  ECAPA-TDNN  (speechbrain/spkrec-ecapa-voxceleb) — speaker-embedding view, orthogonal
                inductive bias (channel/speaker statistics) → decorrelated errors

Each backbone is frozen and its per-layer pooled features are cached once
(src/features_multissl.py). ECAPA yields a single 192-d embedding, represented as a
(1, 192) "one layer" spec so it plugs into the same `_LayerTower`. Only the light
heads (~few hundred K params) train.

Fusion:
  - "concat"  (default, per model-engineer task): per-backbone tower → (B,hid) each,
     concat → (B, n*hid) → projection → shared (B,hid) speech embedding.
  - "mean"    : average the per-backbone embeddings (model_fast behaviour).

Contract is identical to model.py / model_fast.py:
  forward(sp_feats, mu_feat=None, targets=None) -> {5 probs, emb, loss}
  predict(sp_feats, mu_feat=None)               -> {5 probs}
where sp_feats is a list of (B, n_layers_i, dim_i) tensors (one per speech backbone).

NB (docs/PROGRESS.md): frozen-feature fusion is a **diversity/ensemble member**, not a
standalone winner — moonshot-v1 frozen fusion regressed on the leaderboard while a
full XLS-R+AASIST fine-tune won. Use this model's scores as one calibrated stream that
the ensemble-specialist blends with the fine-tuned detector and DF-Arena, not as a drop-in
replacement. The music branch (MERT) remains the genuine edge (MUSIC_FAKE, 27%).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .model import OCSoftmax, BCEHead, _masked, DeepvoiceMultiTask
from .model_fast import _LayerTower


class MultiSSLMultiTask(nn.Module):
    """N heterogeneous speech backbones (cached features) + optional MERT music tower.

    Args:
      speech_specs : list of (n_layers, in_dim) per speech backbone. ECAPA is (1, 192).
      hid          : hidden width of each tower / shared embedding.
      music_spec   : optional (n_layers, in_dim) for the music backbone (MERT).
      fusion       : "concat" (default) or "mean".
      dropout      : tower dropout (regularise the small head against overfit wobble).
    """

    LOSS_W = DeepvoiceMultiTask.LOSS_W

    def __init__(self, speech_specs, hid: int = 256, music_spec=None,
                 fusion: str = "concat", dropout: float = 0.3):
        super().__init__()
        if isinstance(speech_specs[0], int):  # allow a single (n_layers, dim)
            speech_specs = [tuple(speech_specs)]
        self.speech_specs = [tuple(s) for s in speech_specs]
        self.fusion = fusion
        self.hid = hid
        self.sp_towers = nn.ModuleList(
            [_LayerTower(n, d, hid, dropout) for n, d in self.speech_specs])
        if fusion == "concat":
            self.proj = nn.Sequential(
                nn.LayerNorm(hid * len(self.sp_towers)), nn.Dropout(dropout),
                nn.Linear(hid * len(self.sp_towers), hid), nn.GELU())
        elif fusion == "mean":
            self.proj = nn.Identity()
        else:
            raise ValueError(f"fusion must be 'concat' or 'mean', got {fusion!r}")

        # fake heads (OC-Softmax → EER) + presence heads (BCE → AUC)
        self.voice_fake = OCSoftmax(hid)
        self.file_fake = OCSoftmax(hid)
        self.voice_present = BCEHead(hid)
        self.music_present = BCEHead(hid)
        # music branch (own tower), else placeholder on shared speech embedding
        self.has_music_branch = music_spec is not None
        if self.has_music_branch:
            self.music = _LayerTower(music_spec[0], music_spec[1], hid, dropout)
        self.music_fake = OCSoftmax(hid)

    # -- speech fusion ------------------------------------------------------- #
    def _speech_emb(self, sp_feats):
        if torch.is_tensor(sp_feats):
            sp_feats = [sp_feats]
        embs = [tower(f) for tower, f in zip(self.sp_towers, sp_feats)]
        if self.fusion == "concat":
            return self.proj(torch.cat(embs, dim=-1))
        return torch.stack(embs, 0).mean(0)  # mean fusion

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
            loss = loss + L["voice_fake"] * _masked(
                self.voice_fake.loss, emb, targets["voice_fake"], targets.get("voice_fake_mask"))
            loss = loss + L["music_fake"] * _masked(
                self.music_fake.loss, m_emb, targets["music_fake"], targets.get("music_fake_mask"))
            loss = loss + L["voice_present"] * self.voice_present.loss(emb, targets["voice_present"])
            loss = loss + L["music_present"] * self.music_present.loss(emb, targets["music_present"])
            out["loss"] = loss
        return out

    @torch.no_grad()
    def predict(self, sp_feats, mu_feat=None):
        o = self.forward(sp_feats, mu_feat)
        return {k: o[k] for k in
                ("file_fake", "voice_fake", "music_fake", "voice_present", "music_present")}


if __name__ == "__main__":  # offline smoke test: XLS-R + WavLM + ECAPA (concat) + MERT
    torch.manual_seed(0)
    B = 8
    # (n_layers, 2H): XLS-R 25×2048, WavLM 13×1536, ECAPA 1×192 ; MERT 25×2048
    specs = [(25, 2048), (13, 1536), (1, 192)]
    for fusion in ("concat", "mean"):
        m = MultiSSLMultiTask(speech_specs=specs, hid=128, music_spec=(25, 2048),
                              fusion=fusion, dropout=0.3)
        sp = [torch.randn(B, n, d) for n, d in specs]
        mu = torch.randn(B, 25, 2048)
        tg = {"file_fake": torch.tensor([0, 1, 0, 1, 0, 1, 0, 1]),
              "voice_fake": torch.tensor([0, 1, 0, 0, 1, 1, 0, 0]),
              "voice_fake_mask": torch.tensor([1, 1, 1, 0, 1, 1, 0, 0]).bool(),
              "music_fake": torch.tensor([0, 0, 1, 1, 0, 0, 1, 1]),
              "music_fake_mask": torch.tensor([0, 0, 1, 1, 0, 1, 1, 1]).bool(),
              "voice_present": torch.tensor([1, 1, 1, 0, 1, 1, 0, 0]),
              "music_present": torch.tensor([0, 0, 1, 1, 0, 1, 1, 1])}
        out = m(sp, mu, tg)
        for k in ("file_fake", "voice_fake", "music_fake", "voice_present", "music_present"):
            assert out[k].shape == (B,) and 0 <= float(out[k].min()) and float(out[k].max()) <= 1, k
        out["loss"].backward()
        n_par = sum(p.numel() for p in m.parameters()) // 1000
        print(f"MultiSSL[{fusion}] 3-speech+music OK | loss {float(out['loss']):.4f} | {n_par}K params")
