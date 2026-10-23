"""Optional vocal source-separation front-end for the music / mixed-audio path.

Strong background music is the hard part of this competition's "음악/혼합" bucket
(cf. SVDD 2024). Separating vocals before detection, and/or running a parallel
mix + vocals two-path ensemble, is a known win.

Demucs is heavy; keep it optional. If unavailable, `separate_vocals` returns the
input unchanged so the pipeline degrades gracefully.
"""
from __future__ import annotations

import numpy as np

_DEMUCS = None


def _load_demucs():
    global _DEMUCS
    if _DEMUCS is not None:
        return _DEMUCS
    try:
        from demucs.pretrained import get_model
        from demucs.apply import apply_model
        model = get_model("htdemucs")
        model.eval()
        _DEMUCS = (model, apply_model)
    except Exception:
        _DEMUCS = (None, None)
    return _DEMUCS


def separate_vocals(wav: np.ndarray, sr: int) -> np.ndarray:
    """Return the vocals stem (mono). Falls back to the input if demucs missing."""
    model, apply_model = _load_demucs()
    if model is None:
        return wav
    import torch

    x = torch.from_numpy(wav[None, None].astype("float32"))  # (batch, ch, T)
    x = x.repeat(1, 2, 1)  # demucs expects stereo
    with torch.no_grad():
        stems = apply_model(model, x, split=True, overlap=0.1)[0]  # (stem, ch, T)
    names = model.sources  # e.g. ['drums','bass','other','vocals']
    vi = names.index("vocals") if "vocals" in names else -1
    voc = stems[vi].mean(0).cpu().numpy()
    return voc.astype("float32")


if __name__ == "__main__":
    x = np.random.randn(16000).astype("float32") * 0.1
    y = separate_vocals(x, 16000)
    print("in", x.shape, "out", y.shape)
