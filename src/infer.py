"""Inference / submission generation for Dacon 236749 (5-output contract).

Produces `output/submission.csv` with the exact competition columns:
  ID, FILE_FAKE_PROB, VOICE_FAKE_PROB, MUSIC_FAKE_PROB, VOICE_PRESENT_PROB, MUSIC_PRESENT_PROB

Conventions match the official baseline `script.py` (see
_workspace/00_input/baseline_analysis.md) so the output is server-valid:
  - ID = file stem; output rows follow sample_submission.csv order.
  - read sample_submission with utf-8-sig, write submission with utf-8.
  - 4.04 s segments (64,600 samples @ 16 kHz), tile-pad short clips; aggregate the
    fake heads by segment-max; silence (RMS < 1e-5) -> fake 0.
  - offline: HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE set, models loaded from local paths.

The scoring is delegated to a `Scorer` so we can evolve the system without touching
the submission plumbing:
  - MultiTaskScorer: our DeepvoiceMultiTask model emits all 5 probabilities directly.
  - (later) a hybrid scorer: PANNs presence + Demucs-gated per-component + DF-Arena/MERT
    fake ensemble, with a learned FILE fusion (docs/PLAN.md Phase B/D).

Local smoke test (offline, no weights): `python -m src.infer --stub` runs the stub
model over data/test/ and writes a valid submission — validates the format end-to-end.
"""
from __future__ import annotations

import argparse
import csv
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch

SR = 16_000
SEGMENT_SAMPLES = 64_600          # 4.04 s — same as baseline / DF-Arena feature extractor
SILENCE_RMS = 1e-5

PREDICTION_COLUMNS = [
    "FILE_FAKE_PROB", "VOICE_FAKE_PROB", "MUSIC_FAKE_PROB",
    "VOICE_PRESENT_PROB", "MUSIC_PRESENT_PROB",
]
SUPPORTED_AUDIO_EXTENSIONS = {
    ".aac", ".flac", ".m4a", ".mp3", ".ogg", ".opus", ".wav", ".wma",
}

DEFAULT_TEST_DIR = Path("data") / "test"
DEFAULT_SAMPLE_SUBMISSION = Path("data") / "sample_submission.csv"
DEFAULT_OUTPUT_PATH = Path("output") / "submission.csv"


# --------------------------------------------------------------------------- #
# audio io + segmentation (mirror baseline for leaderboard consistency)
# --------------------------------------------------------------------------- #
def load_audio(path: str) -> np.ndarray:
    import librosa
    wav, _ = librosa.load(path, sr=SR, mono=True, dtype=np.float32)
    if wav.size == 0 or not np.isfinite(wav).all():
        raise ValueError(f"Invalid audio: {path}")
    return wav


def get_segment_starts(n: int) -> list[int]:
    if n <= SEGMENT_SAMPLES:
        return [0]
    last = n - SEGMENT_SAMPLES
    starts = list(range(0, last + 1, SEGMENT_SAMPLES))
    if starts[-1] != last:
        starts.append(last)
    return starts


def extract_segment(wav: np.ndarray, start: int) -> np.ndarray:
    if wav.size < SEGMENT_SAMPLES:
        reps = SEGMENT_SAMPLES // wav.size + 1
        return np.tile(wav, reps)[:SEGMENT_SAMPLES].astype(np.float32)
    return wav[start:start + SEGMENT_SAMPLES].astype(np.float32, copy=False)


def rms(wav: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(wav, dtype=np.float64)) + 1e-12))


# --------------------------------------------------------------------------- #
# submission plumbing
# --------------------------------------------------------------------------- #
def read_sample_submission(csv_path: Path):
    with Path(csv_path).open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames
        rows = list(reader)
    if not columns or not rows:
        raise ValueError(f"Invalid sample submission: {csv_path}")
    missing = [c for c in (["ID"] + PREDICTION_COLUMNS) if c not in columns]
    if missing:
        raise ValueError(f"Sample submission missing columns: {missing}")
    for row in rows:
        row["ID"] = str(row["ID"]).strip()
    return columns, rows


def find_audio_files(test_dir: Path) -> dict[str, Path]:
    test_dir = Path(test_dir)
    if not test_dir.is_dir():
        raise FileNotFoundError(f"Test dir not found: {test_dir}")
    files = {p.stem: p for p in test_dir.iterdir()
             if p.is_file() and p.suffix.lower() in SUPPORTED_AUDIO_EXTENSIONS}
    if not files:
        raise FileNotFoundError(f"No audio files in {test_dir}")
    return files


def save_submission(output_path: Path, columns, rows):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------------- #
# scorer: wav -> 5 probabilities
# --------------------------------------------------------------------------- #
class MultiTaskScorer:
    """Our DeepvoiceMultiTask model emits all 5 probabilities. Fake heads are
    aggregated by segment-max (robust to short local manipulations); presence by
    segment-max as well. Silence-gates the fake outputs."""

    def __init__(self, model, device):
        self.model = model.to(device).eval()
        self.device = device

    @torch.no_grad()
    def score(self, wav: np.ndarray) -> dict[str, float]:
        starts = get_segment_starts(wav.size)
        segs = np.stack([extract_segment(wav, s) for s in starts])       # (S, 64600)
        x = torch.from_numpy(segs).to(self.device)
        out = self.model.predict(x)                                       # each (S,)
        agg = {k: float(out[k].max().cpu()) for k in
               ("file_fake", "voice_fake", "music_fake", "voice_present", "music_present")}
        if rms(wav) < SILENCE_RMS:  # silent clip -> not fake
            agg["file_fake"] = agg["voice_fake"] = agg["music_fake"] = 0.0
        return agg


def build_stub_scorer(device):
    from .model import DeepvoiceMultiTask
    model = DeepvoiceMultiTask(hf_id="stub", dim=64)
    return MultiTaskScorer(model, device)


def build_model_scorer(ckpt_path: str, device):
    from .model import DeepvoiceMultiTask
    ck = torch.load(ckpt_path, map_location=device)
    cfg = ck.get("cfg", {})
    model = DeepvoiceMultiTask(
        hf_id=cfg.get("backbone", "facebook/wav2vec2-xls-r-300m"),
        dim=cfg.get("emb_dim", 256),
        freeze_ssl=True, trainable_last_n=0,
        music_hf_id=cfg.get("music_backbone"),
        music_dim=cfg.get("music_emb_dim", 256),
    )
    model.load_state_dict(ck["model"])
    return MultiTaskScorer(model, device)


# --------------------------------------------------------------------------- #
# run
# --------------------------------------------------------------------------- #
def run(scorer, test_dir, sample_submission, output_path):
    columns, rows = read_sample_submission(sample_submission)
    audio_by_id = find_audio_files(test_dir)
    missing = [r["ID"] for r in rows if r["ID"] not in audio_by_id]
    if missing:
        raise ValueError(f"Test audio missing for IDs (first 5): {missing[:5]}")

    for i, row in enumerate(rows):
        wav = load_audio(str(audio_by_id[row["ID"]]))
        s = scorer.score(wav)
        row["FILE_FAKE_PROB"] = round(s["file_fake"], 10)
        row["VOICE_FAKE_PROB"] = round(s["voice_fake"], 10)
        row["MUSIC_FAKE_PROB"] = round(s["music_fake"], 10)
        row["VOICE_PRESENT_PROB"] = round(s["voice_present"], 10)
        row["MUSIC_PRESENT_PROB"] = round(s["music_present"], 10)
        if i % 50 == 0:
            print(f"{i}/{len(rows)}")

    save_submission(output_path, columns, rows)
    print(f"wrote {len(rows)} rows -> {output_path}")
    return rows


def pick_device(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    ap.add_argument("--sample-submission", type=Path, default=DEFAULT_SAMPLE_SUBMISSION)
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--ckpt", default=None, help="trained checkpoint; omit with --stub for format test")
    ap.add_argument("--stub", action="store_true", help="offline stub model (format smoke test)")
    args = ap.parse_args()

    device = pick_device(args.device)
    if args.stub or args.ckpt is None:
        print("[stub scorer — format smoke test, untrained outputs]")
        scorer = build_stub_scorer(device)
    else:
        scorer = build_model_scorer(args.ckpt, device)
    run(scorer, args.test_dir, args.sample_submission, args.output)
