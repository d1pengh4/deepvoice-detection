"""Deepvoice **multi-task** detector: 5 outputs for Dacon 236749.

The competition scores five probabilities per clip (see docs/RESEARCH.md):
  FILE_FAKE_PROB, VOICE_FAKE_PROB, MUSIC_FAKE_PROB, VOICE_PRESENT_PROB, MUSIC_PRESENT_PROB
Final = 0.9*ADS(EER: file 50 / voice 20 / music 30) + 0.1*CPS(AUC: voice/music presence).

Design (docs/PLAN.md §2, "hybrid" option C):
  - Shared SSL front-end (XLS-R / WavLM) + learnable layer fusion + AASIST-lite back-end
    -> a shared utterance embedding driving voice_fake / file_fake / presence heads.
  - Optional **music branch** (own front-end, e.g. MERT) for music_fake, because speech
    SSL collapses on AI-generated music (the baseline DF-Arena applies a *speech* model to
    the accompaniment stem — that is exactly the 27% we can win). When no music backbone is
    configured, music_fake reuses the shared embedding as a placeholder so the 5-output
    contract still runs end-to-end.
  - fake heads = OC-Softmax (rank/separability, matches EER); presence heads = BCE (AUC).
  - **Component-conditional training** via label masking: voice_fake loss only on
    voice-present samples, music_fake only on music-present samples (EER is computed by the
    server on the component-present subset only).

Contract (consumed by train.py / infer.py / ensemble):
  forward(wav, targets=None) -> dict with keys
    file_fake, voice_fake, music_fake, voice_present, music_present  (each (B,) in [0,1], P=fake/present)
    loss (scalar or None), emb (B, dim)

Backbones (HF ids):
  xls-r : "facebook/wav2vec2-xls-r-300m"   wavlm : "microsoft/wavlm-base-plus"
Use hf_id="stub" for an offline CPU smoke test (no HF download).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# SSL front-end with learnable layer weights (+ offline stub for testing)
# --------------------------------------------------------------------------- #
class SSLFrontend(nn.Module):
    def __init__(self, hf_id: str = "facebook/wav2vec2-xls-r-300m", freeze: bool = True,
                 trainable_last_n: int = 0, expected_sr: int = 16000):
        super().__init__()
        self.is_stub = hf_id in (None, "stub")
        self.expected_sr = expected_sr  # e.g. MERT wants 24 kHz; input pipeline is 16 kHz
        if self.is_stub:
            # tiny deterministic feature extractor: (B,T) -> (B, L, H) without any HF download.
            self.hidden = 32
            self.n_layers = 1
            self.stub = nn.Sequential(
                nn.Conv1d(1, self.hidden, kernel_size=10, stride=8), nn.GELU(),
                nn.Conv1d(self.hidden, self.hidden, kernel_size=3, stride=2), nn.GELU(),
            )
            self.layer_w = nn.Parameter(torch.ones(1))
            return

        from transformers import AutoModel
        self.ssl = AutoModel.from_pretrained(hf_id, output_hidden_states=True, trust_remote_code=True)
        self.hidden = self.ssl.config.hidden_size
        n = getattr(self.ssl.config, "num_hidden_layers", 12)
        self.n_layers = n + 1  # + embedding output
        self.layer_w = nn.Parameter(torch.ones(self.n_layers) / self.n_layers)

        if freeze:
            for p in self.ssl.parameters():
                p.requires_grad = False
            enc = getattr(self.ssl, "encoder", None)
            if trainable_last_n > 0 and enc is not None and hasattr(enc, "layers"):
                for lyr in enc.layers[-trainable_last_n:]:
                    for p in lyr.parameters():
                        p.requires_grad = True

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """wav: (B, T) float32 @ 16 kHz -> (B, L, hidden) feature sequence."""
        if self.is_stub:
            x = self.stub(wav.unsqueeze(1))        # (B, H, L')
            return x.transpose(1, 2)               # (B, L', H)
        if self.expected_sr != 16000:              # resample for domain SSLs (e.g. MERT@24k)
            import torchaudio
            wav = torchaudio.functional.resample(wav, 16000, self.expected_sr)
        hs = self.ssl(wav).hidden_states                         # tuple of (B, L, H)
        hs = torch.stack(hs, dim=0)                              # (n_layers, B, L, H)
        n = hs.shape[0]
        lw = self.layer_w[:n] if self.layer_w.numel() >= n else torch.cat(
            [self.layer_w, self.layer_w.new_zeros(n - self.layer_w.numel())])
        w = torch.softmax(lw, dim=0).view(-1, 1, 1, 1)
        return (hs * w).sum(0)                                    # (B, L, H)


# --------------------------------------------------------------------------- #
# AASIST-lite back-end (graph attention over the feature sequence)
# --------------------------------------------------------------------------- #
class GraphAttentionLayer(nn.Module):
    def __init__(self, dim: int, heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
        self.norm2 = nn.LayerNorm(dim)

    def forward(self, x):
        a, _ = self.attn(x, x, x)
        x = self.norm(x + a)
        x = self.norm2(x + self.ff(x))
        return x


class AASISTLite(nn.Module):
    def __init__(self, in_dim: int, dim: int = 256, heads: int = 4, layers: int = 2):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)
        self.blocks = nn.ModuleList([GraphAttentionLayer(dim, heads) for _ in range(layers)])
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: (B, L, in_dim) -> embedding (B, dim)."""
        x = self.proj(feats)
        cls = self.cls.expand(x.size(0), -1, -1)
        x = torch.cat([cls, x], dim=1)
        for blk in self.blocks:
            x = blk(x)
        return x[:, 0]  # cls token as utterance embedding


# --------------------------------------------------------------------------- #
# heads
# --------------------------------------------------------------------------- #
class OCSoftmax(nn.Module):
    """One-class softmax (Zhang et al. 2021). Returns fake-probability in [0,1]
    and (optionally) a margin loss that pulls bonafide toward a tight cone and
    pushes spoof out. Matches EER (ranking/separability), not calibration."""

    def __init__(self, dim: int, m_real: float = 0.9, m_fake: float = 0.2, alpha: float = 20.0):
        super().__init__()
        self.center = nn.Parameter(F.normalize(torch.randn(1, dim), dim=1))
        self.m_real, self.m_fake, self.alpha = m_real, m_fake, alpha

    def cos(self, emb: torch.Tensor) -> torch.Tensor:
        e = F.normalize(emb, dim=1)
        c = F.normalize(self.center, dim=1)
        return (e @ c.t()).squeeze(1)  # (B,), higher = more real

    def fake_prob(self, emb: torch.Tensor) -> torch.Tensor:
        return 1.0 - (self.cos(emb) + 1.0) / 2.0  # cos in [-1,1] -> P(fake) in [0,1]

    def loss(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        """labels: 0=real/bonafide, 1=fake/spoof."""
        cos = self.cos(emb)
        real_mask = labels == 0
        margin = torch.where(real_mask, self.m_real, self.m_fake)
        sign = torch.where(real_mask, 1.0, -1.0)
        return F.softplus(self.alpha * sign * (margin - cos)).mean()


class BCEHead(nn.Module):
    """Binary head (sigmoid). Used for presence (AUC) and optionally file/linear fake."""

    def __init__(self, dim: int):
        super().__init__()
        self.fc = nn.Linear(dim, 1)

    def prob(self, emb: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc(emb).squeeze(1))

    def loss(self, emb: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        logit = self.fc(emb).squeeze(1)
        return F.binary_cross_entropy_with_logits(logit, labels.float())


# --------------------------------------------------------------------------- #
# full multi-task model
# --------------------------------------------------------------------------- #
def _masked(loss_fn, emb, labels, mask):
    """Apply a head loss on the subset selected by `mask` (bool (B,)). 0 if empty."""
    if mask is None:
        return loss_fn(emb, labels)
    if mask.dtype != torch.bool:
        mask = mask.bool()
    if mask.sum() == 0:
        return emb.sum() * 0.0  # keep graph, zero contribution
    return loss_fn(emb[mask], labels[mask])


class DeepvoiceMultiTask(nn.Module):
    """5-output detector. See module docstring for the contract.

    targets (all optional, per-batch tensors of shape (B,)):
      file_fake, voice_fake, music_fake            -> {0,1}
      voice_present, music_present                 -> {0,1}
      voice_fake_mask, music_fake_mask             -> bool, which samples count for that EER
    Loss weights follow the effective metric weights (docs/RESEARCH.md §1) so the
    optimiser spends capacity where the score lives.
    """

    LOSS_W = {  # effective metric contribution
        "file_fake": 0.45, "music_fake": 0.27, "voice_fake": 0.18,
        "voice_present": 0.05, "music_present": 0.05,
    }

    def __init__(self, hf_id="facebook/wav2vec2-xls-r-300m", dim=256,
                 freeze_ssl=True, trainable_last_n=0,
                 music_hf_id=None, music_dim=256, music_sr=24000):
        super().__init__()
        # shared speech path
        self.frontend = SSLFrontend(hf_id, freeze=freeze_ssl, trainable_last_n=trainable_last_n)
        self.backend = AASISTLite(self.frontend.hidden, dim=dim)
        # fake heads
        self.voice_fake = OCSoftmax(dim)
        self.file_fake = OCSoftmax(dim)
        # presence heads
        self.voice_present = BCEHead(dim)
        self.music_present = BCEHead(dim)
        # music branch: own front-end (e.g. MERT@24k) if configured, else reuse shared embedding.
        self.has_music_branch = music_hf_id not in (None, "", "none")
        if self.has_music_branch:
            self.music_frontend = SSLFrontend(music_hf_id, freeze=freeze_ssl,
                                              trainable_last_n=trainable_last_n, expected_sr=music_sr)
            self.music_backend = AASISTLite(self.music_frontend.hidden, dim=music_dim)
            self.music_fake = OCSoftmax(music_dim)
        else:
            self.music_fake = OCSoftmax(dim)  # placeholder on shared embedding

    def forward(self, wav, targets=None):
        feats = self.frontend(wav)
        emb = self.backend(feats)                    # (B, dim) shared speech embedding
        if self.has_music_branch:
            m_emb = self.music_backend(self.music_frontend(wav))
        else:
            m_emb = emb

        out = {
            "file_fake": self.file_fake.fake_prob(emb),
            "voice_fake": self.voice_fake.fake_prob(emb),
            "music_fake": self.music_fake.fake_prob(m_emb),
            "voice_present": self.voice_present.prob(emb),
            "music_present": self.music_present.prob(emb),
            "emb": emb,
            "loss": None,
        }
        if targets is not None:
            loss = 0.0
            if "file_fake" in targets:
                loss = loss + self.LOSS_W["file_fake"] * self.file_fake.loss(emb, targets["file_fake"])
            if "voice_fake" in targets:
                loss = loss + self.LOSS_W["voice_fake"] * _masked(
                    self.voice_fake.loss, emb, targets["voice_fake"], targets.get("voice_fake_mask"))
            if "music_fake" in targets:
                loss = loss + self.LOSS_W["music_fake"] * _masked(
                    self.music_fake.loss, m_emb, targets["music_fake"], targets.get("music_fake_mask"))
            if "voice_present" in targets:
                loss = loss + self.LOSS_W["voice_present"] * self.voice_present.loss(emb, targets["voice_present"])
            if "music_present" in targets:
                loss = loss + self.LOSS_W["music_present"] * self.music_present.loss(emb, targets["music_present"])
            out["loss"] = loss
        return out

    @torch.no_grad()
    def predict(self, wav):
        """Inference helper -> dict of the 5 probabilities (each (B,) in [0,1])."""
        out = self.forward(wav)
        return {k: out[k] for k in
                ("file_fake", "voice_fake", "music_fake", "voice_present", "music_present")}


if __name__ == "__main__":  # offline CPU smoke test (no HF download)
    torch.manual_seed(0)
    m = DeepvoiceMultiTask(hf_id="stub", dim=64)
    x = torch.randn(4, 16000)
    targets = {
        "file_fake": torch.tensor([0, 1, 0, 1]),
        "voice_fake": torch.tensor([0, 1, 0, 0]),
        "voice_fake_mask": torch.tensor([True, True, True, False]),
        "music_fake": torch.tensor([0, 0, 1, 1]),
        "music_fake_mask": torch.tensor([False, False, True, True]),
        "voice_present": torch.tensor([1, 1, 1, 0]),
        "music_present": torch.tensor([0, 0, 1, 1]),
    }
    out = m(x, targets)
    print("keys:", sorted(out.keys()))
    for k in ("file_fake", "voice_fake", "music_fake", "voice_present", "music_present"):
        v = out[k]
        assert v.shape == (4,) and float(v.min()) >= 0 and float(v.max()) <= 1, (k, v)
    print("probs OK, all in [0,1]")
    out["loss"].backward()
    print("loss:", float(out["loss"]), "| backward OK")
    p = m.predict(x)
    print("predict keys:", sorted(p.keys()))
