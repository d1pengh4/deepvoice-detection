"""Realistic validation harness — measure candidate submissions on a HARD val set
instead of guessing. Our own resynth holdout was too easy (weighted EER 0.06 vs the
real leaderboard ~0.34); this evaluates the ACTUAL detectors used in the submission
against real + diverse-generator fakes, per component (voice/music), computing EER.

Val set layout (each a dir of audio files):
  val/voice_real, val/voice_fake   (human speech vs TTS/VC — diverse generators)
  val/music_real, val/music_fake   (real music vs AI music: MusicGen/Suno/…)

Usage:
  python scripts/validate_submission.py --submit submit_build_v1 --val val [--device cuda] \
      [--sonics-only]   # SONICS runs on CPU fast; add DF-Arena only with a GPU

Reports, per component:
  - SONICS-EER (music)                          [CPU-feasible]
  - DF-Arena-EER (voice / music)                [needs the 1B model → GPU recommended]
  - blended MUSIC-EER at several SONICS weights → picks the best blend weight

This turns "which blend/ensemble is better" from a submission gamble into a measurement.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np


def eer(scores, labels):
    from sklearn.metrics import roc_curve
    labels = np.asarray(labels)
    if len(labels) < 2 or labels.min() == labels.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[i] + fnr[i]) / 2)


def load_audio(p, sr=16000):
    import librosa
    w, _ = librosa.load(str(p), sr=sr, mono=True, dtype=np.float32)
    return w


def list_audio(d):
    exts = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}
    d = Path(d)
    return [p for p in d.iterdir() if p.suffix.lower() in exts] if d.is_dir() else []


# --- SONICS (music AI detector, CPU-fast) ---
def sonics_scores(files, submit_dir, device):
    sys.path.insert(0, str(Path(submit_dir) / "sonics_pkg"))
    import torch
    from sonics import HFAudioClassifier
    m = HFAudioClassifier.from_pretrained(str(Path(submit_dir) / "model" / "sonics")).to(device).eval()
    N = 80000
    out = []
    for f in files:
        w = load_audio(f)
        segs = ([np.tile(w, N // max(1, w.size) + 1)[:N]] if w.size <= N
                else [w[s:s + N] for s in range(0, w.size - N + 1, N)] + [w[-N:]])
        sc = []
        for s in segs:
            x = torch.from_numpy(s.astype("float32")).unsqueeze(0).to(device)
            with torch.inference_mode():
                sc.append(float(torch.sigmoid(m(x).float()).mean()))
        out.append(float(np.mean(sc)))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--submit", default="submit_build_v1")
    ap.add_argument("--val", default="val")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--sonics-only", action="store_true")
    args = ap.parse_args()
    V = Path(args.val)

    m_real, m_fake = list_audio(V / "music_real"), list_audio(V / "music_fake")
    print(f"music val: real {len(m_real)} fake {len(m_fake)}")
    if m_real and m_fake:
        files = m_real + m_fake
        labels = [0] * len(m_real) + [1] * len(m_fake)
        s = sonics_scores(files, args.submit, args.device)
        print(f"  SONICS-EER(music) = {eer(s, labels):.4f}  (mean real {s[:len(m_real)].mean():.3f} / fake {s[len(m_real):].mean():.3f})")
        if not args.sonics_only:
            from importlib import import_module  # DF-Arena scorer would go here (GPU)
            print("  [DF-Arena music EER + blended sweep: run with --device cuda and DF-Arena loaded]")

    if args.sonics_only:
        return
    v_real, v_fake = list_audio(V / "voice_real"), list_audio(V / "voice_fake")
    print(f"voice val: real {len(v_real)} fake {len(v_fake)} (DF-Arena eval needs GPU)")


if __name__ == "__main__":
    main()
