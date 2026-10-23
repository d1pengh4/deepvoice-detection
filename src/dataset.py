"""Audio dataset + protocol loading for the **5-output** deepvoice task.

Reads a manifest CSV. Beyond the file-level label, each row carries component
labels so the model can be trained with per-component masking (docs/PLAN.md §3.5):

  path, label, has_voice, has_music, voice_fake, music_fake,
  source, generator, orig_id, lang, sr, dur, codec, split, notes

Semantics (matches the competition's component_labels.json taxonomy —
singing/rapping count as VOICE, instruments/accompaniment as MUSIC):
  label        : FILE_FAKE (1 = the file contains generated/manipulated audio)
  has_voice    : VOICE_PRESENT target (1/0)
  has_music    : MUSIC_PRESENT target (1/0)
  voice_fake   : VOICE_FAKE target, only defined where has_voice=1 (else masked)
  music_fake   : MUSIC_FAKE target, only defined where has_music=1 (else masked)

Missing component columns are filled with safe defaults (speech-only real/fake) so
older manifests still load. `split_leave_one_generator` gives the unseen protocol.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

try:
    import soundfile as sf
    import librosa
except Exception:  # pragma: no cover
    sf = librosa = None

SR = 16000

COMPONENT_DEFAULTS = {  # applied when a manifest lacks component columns
    "has_voice": 1, "has_music": 0, "voice_fake": None, "music_fake": None,
}


def load_audio(path: str, sr: int = SR) -> np.ndarray:
    wav, in_sr = sf.read(path, dtype="float32")
    if wav.ndim > 1:
        wav = wav.mean(1)
    if in_sr != sr:
        wav = librosa.resample(wav, orig_sr=in_sr, target_sr=sr)
    return wav


def crop_or_pad(wav: np.ndarray, n: int, random: bool = True) -> np.ndarray:
    if len(wav) >= n:
        start = np.random.randint(0, len(wav) - n + 1) if random else (len(wav) - n) // 2
        return wav[start:start + n]
    return np.pad(wav, (0, n - len(wav)))


def _fill_components(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure component columns exist. Defaults assume speech-only samples where the
    voice-fake status mirrors the file label; music absent."""
    df = df.copy()
    if "has_voice" not in df:
        df["has_voice"] = COMPONENT_DEFAULTS["has_voice"]
    if "has_music" not in df:
        df["has_music"] = COMPONENT_DEFAULTS["has_music"]
    if "voice_fake" not in df:
        df["voice_fake"] = df["label"].where(df["has_voice"] == 1, other=np.nan)
    if "music_fake" not in df:
        df["music_fake"] = df["label"].where(df["has_music"] == 1, other=np.nan)
    return df


class DeepvoiceDataset(Dataset):
    def __init__(self, manifest, augment=None, dur_s: float = 4.0,
                 train: bool = True, sr: int = SR):
        df = pd.read_csv(manifest) if isinstance(manifest, str) else manifest
        self.df = _fill_components(df).reset_index(drop=True)
        self.augment = augment
        self.n = int(dur_s * sr)
        self.train = train
        self.sr = sr

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        wav = load_audio(row["path"], self.sr)
        wav = crop_or_pad(wav, self.n, random=self.train)
        if self.augment is not None and self.train:
            wav = self.augment(wav, self.sr)
            wav = crop_or_pad(wav, self.n, random=False)  # codec can change length

        has_voice = int(row["has_voice"])
        has_music = int(row["has_music"])
        vf = row["voice_fake"]
        mf = row["music_fake"]
        target = {
            "file_fake": int(row["label"]),
            "voice_present": has_voice,
            "music_present": has_music,
            "voice_fake": int(vf) if pd.notna(vf) else 0,
            "music_fake": int(mf) if pd.notna(mf) else 0,
            "voice_fake_mask": bool(has_voice and pd.notna(vf)),
            "music_fake_mask": bool(has_music and pd.notna(mf)),
        }
        return torch.from_numpy(wav.astype("float32")), target


_TARGET_KEYS = ["file_fake", "voice_fake", "music_fake", "voice_present", "music_present"]
_MASK_KEYS = ["voice_fake_mask", "music_fake_mask"]


def collate(batch):
    wavs, targets = zip(*batch)
    out = {k: torch.tensor([t[k] for t in targets], dtype=torch.long) for k in _TARGET_KEYS}
    for k in _MASK_KEYS:
        out[k] = torch.tensor([t[k] for t in targets], dtype=torch.bool)
    return torch.stack(wavs), out


# --------------------------------------------------------------------------- #
# unseen split protocols
# --------------------------------------------------------------------------- #
def split_leave_one_generator(manifest, holdout_generator: str, val_real_frac: float = 0.3):
    """(train_df, val_df) for an unseen-generator protocol:
      val   = holdout-generator fakes + a real slice (for a balanced EER on unseen artefacts)
      train = the remaining real + all non-holdout fakes
    Real is split by row so it appears in BOTH train and val as the bonafide class
    (required — else the fake heads have no negatives), but the same rows are not shared."""
    df = pd.read_csv(manifest) if isinstance(manifest, str) else manifest
    holdout_fakes = df[(df["label"] == 1) & (df["generator"] == holdout_generator)]
    other_fakes = df[(df["label"] == 1) & (df["generator"] != holdout_generator)]
    real = df[df["label"] == 0]
    val_real = real.sample(frac=val_real_frac, random_state=0) if len(real) else real
    train_real = real.drop(val_real.index)
    train = pd.concat([train_real, other_fakes]).reset_index(drop=True)
    val = pd.concat([val_real, holdout_fakes]).reset_index(drop=True)
    return train, val


def build_manifest_from_dirs(real_dir: str, gen_root: str, out_csv: str):
    """Scaffold a manifest from data/raw (real) + data/generated/<gen>/ (fake).
    Component columns are left at defaults; fill them in the data pipeline."""
    rows = []
    for p in Path(real_dir).rglob("*"):
        if p.suffix.lower() in {".wav", ".flac", ".mp3"}:
            rows.append({"path": str(p), "label": 0, "source": "real", "generator": "none"})
    for gen in Path(gen_root).iterdir():
        if not gen.is_dir():
            continue
        for p in gen.rglob("*"):
            if p.suffix.lower() in {".wav", ".flac", ".mp3"}:
                rows.append({"path": str(p), "label": 1, "source": "generated", "generator": gen.name})
    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)
    print(f"wrote {len(df)} rows -> {out_csv}")
    return df
