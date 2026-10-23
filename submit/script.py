#!/usr/bin/env python3
"""Dacon 236749 submission — OUR model (offline, raw audio -> 5 outputs).

Pipeline (matches training in scripts/colab_train_fast.py):
  for each test clip: sliding 64,600-sample windows -> per-backbone per-layer mean⊕std
  pooled features (XLS-R-300M + WavLM speech, MERT@24k music), averaged over windows
  -> FastMultiTask heads -> 5 probabilities. Aggregation: segment-mean of pooled features.

Offline: all weights loaded from ./model/ ; HF offline flags set. Output columns and ID
format follow the official baseline (docs baseline_analysis): ID = file stem, utf-8,
sliding window; silence-gate fake outputs.
"""
import os, csv, sys
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import torch

BASE = Path(__file__).resolve().parent
MODEL = BASE / "model"
sys.path.insert(0, str(BASE))  # bundled 'src' package (features, model, model_fast)

SR = 16000
SEG = 64600
HOP = 48000  # window hop for aggregation
SILENCE_RMS = 1e-5
PRED_COLS = ["FILE_FAKE_PROB", "VOICE_FAKE_PROB", "MUSIC_FAKE_PROB",
             "VOICE_PRESENT_PROB", "MUSIC_PRESENT_PROB"]
EXTS = {".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".wma"}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# backbone dirs bundled under model/  (local paths, offline)
SPEECH = [str(MODEL / "xls-r-300m"), str(MODEL / "wavlm-base-plus")]
MUSIC = str(MODEL / "mert-v1-330m")
HEADS = MODEL / "heads.pt"


def load_audio(path):
    import librosa
    w, _ = librosa.load(path, sr=SR, mono=True, dtype=np.float32)
    return w


def windows(w):
    if len(w) <= SEG:
        reps = SEG // max(1, len(w)) + 1
        return [np.tile(w, reps)[:SEG].astype(np.float32)]
    outs = []
    for s in range(0, len(w) - SEG + 1, HOP):
        outs.append(w[s:s + SEG].astype(np.float32))
    if (len(w) - SEG) % HOP:
        outs.append(w[-SEG:].astype(np.float32))
    return outs


def main():
    from src.features import load_ssl, extract_pooled
    from src.model_fast import FastMultiTask

    ck = torch.load(HEADS, map_location=DEVICE)
    speech_specs = ck["speech_specs"]; music_spec = ck.get("music_spec")
    model = FastMultiTask(speech_specs=speech_specs, hid=ck.get("hid", 256),
                          music_spec=music_spec, dropout=0.0).to(DEVICE).eval()
    model.load_state_dict(ck["model"])
    ssl_speech = [load_ssl(p, DEVICE) for p in SPEECH]
    ssl_music = load_ssl(MUSIC, DEVICE) if music_spec is not None else None

    test_dir = BASE / "data" / "test"
    sample = BASE / "data" / "sample_submission.csv"
    with open(sample, "r", encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f)); cols = ["ID"] + PRED_COLS
    files = {p.stem: p for p in test_dir.iterdir() if p.suffix.lower() in EXTS}

    @torch.no_grad()
    def clip_feats(wav, ssl, sr):
        ws = np.stack(windows(wav))
        x = torch.from_numpy(ws).to(DEVICE)
        f = extract_pooled(ssl, x, sr)          # (n_win, n_layers, 2H)
        return f.mean(0, keepdim=True)          # (1, n_layers, 2H) avg over windows

    for r in rows:
        wav = load_audio(str(files[r["ID"]]))
        sp = [clip_feats(wav, s, 16000) for s in ssl_speech]
        mu = clip_feats(wav, ssl_music, 24000) if ssl_music is not None else None
        with torch.no_grad():
            o = model.predict(sp, mu)
        p = {k: float(o[k][0].cpu()) for k in o}
        if np.sqrt(np.mean(wav.astype(np.float64) ** 2) + 1e-12) < SILENCE_RMS:
            p["file_fake"] = p["voice_fake"] = p["music_fake"] = 0.0
        r["FILE_FAKE_PROB"] = round(p["file_fake"], 8)
        r["VOICE_FAKE_PROB"] = round(p["voice_fake"], 8)
        r["MUSIC_FAKE_PROB"] = round(p["music_fake"], 8)
        r["VOICE_PRESENT_PROB"] = round(p["voice_present"], 8)
        r["MUSIC_PRESENT_PROB"] = round(p["music_present"], 8)

    out = BASE / "output" / "submission.csv"; out.parent.mkdir(exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols); wr.writeheader(); wr.writerows(rows)
    print(f"wrote {len(rows)} -> {out}")


if __name__ == "__main__":
    main()
