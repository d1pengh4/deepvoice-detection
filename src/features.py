"""Precompute **frozen-SSL features** once and cache → train light heads fast.

All our SSL backbones (XLS-R, WavLM, MERT, DF-Arena) are frozen, so running them
every training step is pure waste (MERT made an epoch 20x slower — docs/PROGRESS.md).
Instead extract per-clip **per-layer mean+std pooled** features once, cache them, and
train `src/model_fast.py` heads on the cache. Pooling to (n_layers, 2*H) keeps the
multi-layer information (learnable layer weighting stays meaningful) while dropping the
huge time axis, so the cache is tiny (~100 KB/clip) and training is seconds/epoch.

extract_pooled(ssl, wav) -> (B, n_layers, 2*H)  [mean⊕std over time, per layer]
"""
from __future__ import annotations

import numpy as np
import torch


@torch.no_grad()
def extract_pooled(ssl, wav: torch.Tensor, expected_sr: int = 16000) -> torch.Tensor:
    """ssl: a HF AutoModel(output_hidden_states=True). wav: (B, T) @16k.
    Returns (B, n_layers, 2*H): per-layer [mean; std] pooled over time."""
    if expected_sr != 16000:
        import torchaudio
        wav = torchaudio.functional.resample(wav, 16000, expected_sr)
    hs = ssl(wav).hidden_states                       # tuple L of (B, T, H)
    hs = torch.stack(hs, dim=1)                       # (B, n_layers, T, H)
    mean = hs.mean(2)                                 # (B, n_layers, H)
    std = hs.std(2)
    return torch.cat([mean, std], dim=-1)             # (B, n_layers, 2H)


def load_ssl(hf_id: str, device: str):
    from transformers import AutoModel
    m = AutoModel.from_pretrained(hf_id, output_hidden_states=True, trust_remote_code=True)
    return m.to(device).eval()


@torch.no_grad()
def cache_features(hf_id: str, wavs: list[np.ndarray], device: str, expected_sr: int = 16000,
                   batch: int = 16, seg: int = 64600) -> np.ndarray:
    """Extract pooled features for a list of 16k mono clips (padded/cropped to `seg`).
    Returns (N, n_layers, 2H) float32 — cache with np.save."""
    ssl = load_ssl(hf_id, device)
    feats = []
    for i in range(0, len(wavs), batch):
        chunk = wavs[i:i + batch]
        arr = np.stack([_fit(w, seg) for w in chunk])
        x = torch.from_numpy(arr).to(device)
        f = extract_pooled(ssl, x, expected_sr).cpu().numpy().astype(np.float32)
        feats.append(f)
    del ssl
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(feats, 0)


def _fit(w: np.ndarray, n: int) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32)
    if len(w) >= n:
        return w[:n]
    reps = n // len(w) + 1
    return np.tile(w, reps)[:n]
