"""Cache frozen features for a **heterogeneous set of speech backbones** for the
multi-SSL ensemble (src/model_multissl.py).

Two kinds of backbone:
  1. HF SSL (XLS-R, WavLM, MERT): AutoModel with output_hidden_states → per-layer
     mean⊕std pooled features (B, n_layers, 2H). Reuses src.features.cache_features.
  2. ECAPA-TDNN (speechbrain/spkrec-ecapa-voxceleb): a speaker-verification encoder
     that yields a single 192-d utterance embedding. We wrap it as a one-"layer"
     feature (B, 1, 192) so it plugs into the same `_LayerTower`. This adds an
     orthogonal (speaker/channel-statistics) view to the SSL backbones → decorrelated
     errors, which is the whole point of an ensemble on an *unseen*-generator task.

A backbone id is treated as ECAPA when it contains "ecapa" (case-insensitive); the
music backbone (MERT) needs expected_sr=24000, everything else 16000.

cache_backbone(bb, wavs, device)          -> (N, n_layers, F) float32
cache_all(speech_bbs, music_bb, wavs, ..) -> (list[np.ndarray] speech, np.ndarray|None music)
"""
from __future__ import annotations

import numpy as np
import torch

from .features import cache_features  # HF SSL path (per-layer mean⊕std pooled)


def _is_ecapa(hf_id: str) -> bool:
    return "ecapa" in (hf_id or "").lower()


def expected_sr_for(hf_id: str) -> int:
    """MERT wants 24 kHz; XLS-R/WavLM/ECAPA are 16 kHz."""
    return 24000 if "mert" in (hf_id or "").lower() else 16000


def _fit(w: np.ndarray, n: int) -> np.ndarray:
    w = np.asarray(w, dtype=np.float32)
    if len(w) >= n:
        return w[:n]
    reps = n // len(w) + 1
    return np.tile(w, reps)[:n]


@torch.no_grad()
def cache_ecapa(wavs: list[np.ndarray], device: str, model_id: str = "speechbrain/spkrec-ecapa-voxceleb",
                batch: int = 16, seg: int = 64600) -> np.ndarray:
    """ECAPA-TDNN utterance embeddings → (N, 1, 192) float32.

    Requires speechbrain (`colab install speechbrain`). Returns a one-layer feature so
    the same tower/cache machinery in model_multissl works unchanged.
    """
    from speechbrain.inference.speaker import EncoderClassifier
    clf = EncoderClassifier.from_hparams(
        source=model_id, run_opts={"device": device},
        savedir=f"/tmp/sb_{model_id.split('/')[-1]}")
    feats = []
    for i in range(0, len(wavs), batch):
        chunk = wavs[i:i + batch]
        arr = np.stack([_fit(w, seg) for w in chunk])          # (b, seg) @16k
        x = torch.from_numpy(arr).to(device)
        emb = clf.encode_batch(x)                              # (b, 1, 192)
        if emb.dim() == 2:
            emb = emb.unsqueeze(1)
        feats.append(emb.detach().cpu().numpy().astype(np.float32))
    del clf
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(feats, 0)                            # (N, 1, 192)


def cache_backbone(hf_id: str, wavs: list[np.ndarray], device: str,
                   batch: int = 16, seg: int = 64600) -> np.ndarray:
    """Dispatch one backbone id to the right extractor → (N, n_layers, F)."""
    if _is_ecapa(hf_id):
        return cache_ecapa(wavs, device, hf_id, batch=batch, seg=seg)
    return cache_features(hf_id, wavs, device, expected_sr=expected_sr_for(hf_id),
                          batch=batch, seg=seg)


def cache_all(speech_bbs: list[str], music_bb: str | None, wavs: list[np.ndarray],
              device: str, batch: int = 16, seg: int = 64600,
              log=lambda m: None):
    """Cache every speech backbone (+ optional music backbone) for the same clips.

    Returns (sp_feats, mu_feat, specs):
      sp_feats : list[np.ndarray]  aligned with the backbones that succeeded
      mu_feat  : np.ndarray | None
      specs    : dict with 'speech_backbones', 'speech_specs', 'music_spec', 'errors'
    """
    sp_feats, ok_bbs, errors = [], [], {}
    for bb in speech_bbs:
        try:
            log(f"extracting {bb}")
            f = cache_backbone(bb, wavs, device, batch=batch, seg=seg)
            sp_feats.append(f)
            ok_bbs.append(bb)
            log(f"  {bb} -> {f.shape}")
        except Exception as e:  # keep going; an ensemble tolerates a missing member
            errors[bb] = str(e)[:160]
            log(f"  {bb} FAILED: {str(e)[:80]}")
    mu_feat = None
    if music_bb:
        try:
            log(f"extracting music {music_bb}")
            mu_feat = cache_backbone(music_bb, wavs, device, batch=batch, seg=seg)
            log(f"  music {music_bb} -> {mu_feat.shape}")
        except Exception as e:
            errors[music_bb] = str(e)[:160]
            log(f"  music {music_bb} FAILED: {str(e)[:80]}")
    specs = {
        "speech_backbones": ok_bbs,
        "speech_specs": [(int(f.shape[1]), int(f.shape[2])) for f in sp_feats],
        "music_spec": (int(mu_feat.shape[1]), int(mu_feat.shape[2])) if mu_feat is not None else None,
        "errors": errors,
    }
    return sp_feats, mu_feat, specs


if __name__ == "__main__":  # offline: verify dispatch + ECAPA one-layer shape wrapping
    import numpy as _np
    # ECAPA id routes to cache_ecapa (needs speechbrain); just verify dispatch logic here.
    assert _is_ecapa("speechbrain/spkrec-ecapa-voxceleb")
    assert not _is_ecapa("microsoft/wavlm-base-plus")
    assert expected_sr_for("m-a-p/MERT-v1-330M") == 24000
    assert expected_sr_for("facebook/wav2vec2-xls-r-300m") == 16000
    assert _fit(_np.zeros(100, _np.float32), 64600).shape == (64600,)
    print("features_multissl dispatch/shape logic OK")
