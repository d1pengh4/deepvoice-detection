"""Merge all music-axis sources into data/manifest_music_v2.csv with per-generator
labels and the unseen-split protocol. Runs LOCALLY (no GPU) after you download the
generated corpora from Colab.

Sources merged (any subset that exists):
  --inputs   one or more manifest CSVs already in the FIELDS schema
             (e.g. musicgen_out/manifest_musicgen.csv, stableaudio_out/manifest_stableaudio.csv,
              the resynth build manifest.csv which carries matched real+resynth music rows).
  --dirs     GEN=DIR pairs of raw wav dirs to auto-label as music_fake=1 for generator GEN
             (fallback when a manifest wasn't produced), e.g. musicgen=./data/generated/musicgen
  --real-music  a dir of REAL music wavs -> real negatives (music_fake=0), needed so the
             detector has a balanced real/fake music contrast (bias control).

Split protocol (the whole point — see docs/PROGRESS.md session 7-8):
  - Generators in TRAIN_GENS (default: musicgen, resynth codecs) -> split=train
  - Generators in VAL_GENS   (default: stableaudio, suno)        -> split=val   (UNSEEN family)
  - Real music is split 70/30 train/val by a stable hash so both sides have real negatives.
  Rows that already carry an explicit split keep it unless --force-split is passed.

Usage:
  python scripts/build_music_manifest_v2.py \
    --inputs data/generated/musicgen/manifest_musicgen.csv \
             data/generated/stableaudio/manifest_stableaudio.csv \
             data/generated/gen/manifest.csv \
    --real-music data/raw/fma_small \
    --out data/manifest_music_v2.csv

Prints a bias/coverage audit (per-generator counts, real/fake balance, split balance)
for the 2nd-round '학습데이터 구성 보고서'.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import os
from collections import Counter, defaultdict
from pathlib import Path

FIELDS = ["path", "label", "has_voice", "has_music", "voice_fake", "music_fake",
          "source", "generator", "orig_id", "lang", "sr", "dur", "codec", "split", "notes"]

TRAIN_GENS = {"musicgen", "encodec", "dac", "griffinlim", "hifigan", "bigvgan"}
VAL_GENS = {"stableaudio", "suno", "acestep", "audioldm2", "musicgen-medium"}

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}


def _blank_row():
    return {k: "" for k in FIELDS}


def _hash_split(key: str, val_frac: float = 0.30) -> str:
    h = int(hashlib.md5(key.encode()).hexdigest(), 16) % 1000
    return "val" if h < int(val_frac * 1000) else "train"


def _dur(path: str) -> float:
    try:
        import soundfile as sf
        info = sf.info(path)
        return round(info.frames / info.samplerate, 2)
    except Exception:
        return ""


def load_manifest(csv_path: str) -> list[dict]:
    rows = []
    with open(csv_path, newline="") as fh:
        rd = csv.DictReader(fh)
        for r in rd:
            row = _blank_row()
            for k in FIELDS:
                if k in r and r[k] is not None:
                    row[k] = r[k]
            # only keep music-relevant rows (has_music truthy) or any music_fake label
            if str(row.get("has_music")) in ("1", "1.0", "True", "true"):
                rows.append(row)
            elif str(row.get("music_fake")) in ("0", "1", "0.0", "1.0"):
                row["has_music"] = 1
                rows.append(row)
    return rows


def scan_dir(gen: str, d: str, music_fake: int) -> list[dict]:
    rows = []
    base = Path(d)
    if not base.exists():
        print(f"  [warn] dir missing: {d}")
        return rows
    for p in sorted(base.rglob("*")):
        if p.suffix.lower() not in AUDIO_EXTS:
            continue
        row = _blank_row()
        row.update(path=str(p), label=(1 if music_fake else 0), has_voice=0, has_music=1,
                   voice_fake="", music_fake=music_fake,
                   source=("generated" if music_fake else "real"),
                   generator=(gen if music_fake else "none"),
                   orig_id=p.stem, lang="none", sr=16000, dur=_dur(str(p)),
                   codec="", split="",
                   notes=("ai_music" if music_fake else "real_music"))
        rows.append(row)
    return rows


def assign_split(row: dict, force: bool) -> str:
    cur = str(row.get("split") or "").strip()
    if cur in ("train", "val") and not force:
        return cur
    gen = str(row.get("generator") or "").strip().lower()
    is_fake = str(row.get("music_fake")) in ("1", "1.0", "True", "true")
    if is_fake:
        if gen in VAL_GENS:
            return "val"
        if gen in TRAIN_GENS:
            return "train"
        # unknown generator -> treat as unseen (val) to be safe/honest
        return "val"
    # real music -> stable hash split so both sides have negatives
    return _hash_split(row.get("orig_id") or row.get("path") or "", 0.30)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="*", default=[], help="manifest CSVs in FIELDS schema")
    ap.add_argument("--dirs", nargs="*", default=[], help="GEN=DIR raw fake wav dirs")
    ap.add_argument("--real-music", default=None, help="dir of real music wavs (negatives)")
    ap.add_argument("--out", default="data/manifest_music_v2.csv")
    ap.add_argument("--force-split", action="store_true",
                    help="reassign split by generator even if a split is already set")
    args = ap.parse_args()

    rows: list[dict] = []
    for csv_path in args.inputs:
        if os.path.exists(csv_path):
            got = load_manifest(csv_path)
            print(f"  + {len(got):5d} music rows from {csv_path}")
            rows += got
        else:
            print(f"  [warn] input missing: {csv_path}")

    for spec in args.dirs:
        if "=" not in spec:
            print(f"  [warn] bad --dirs spec (want GEN=DIR): {spec}")
            continue
        gen, d = spec.split("=", 1)
        got = scan_dir(gen.strip(), d.strip(), music_fake=1)
        print(f"  + {len(got):5d} fake rows scanned for gen={gen} from {d}")
        rows += got

    if args.real_music:
        got = scan_dir("none", args.real_music, music_fake=0)
        print(f"  + {len(got):5d} REAL music rows from {args.real_music}")
        rows += got

    # de-dup by resolved path (keep first)
    seen, deduped = set(), []
    for r in rows:
        key = os.path.abspath(r["path"]) if r.get("path") else id(r)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(r)
    rows = deduped

    # assign splits
    for r in rows:
        r["split"] = assign_split(r, args.force_split)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)

    # ---- audit (for 학습데이터 구성 보고서) ----
    gen_c = Counter(str(r.get("generator") or "none") for r in rows)
    split_c = Counter(r["split"] for r in rows)
    fake_c = Counter("fake" if str(r.get("music_fake")) in ("1", "1.0") else "real" for r in rows)
    split_gen = defaultdict(Counter)
    for r in rows:
        lbl = "fake" if str(r.get("music_fake")) in ("1", "1.0") else "real"
        split_gen[r["split"]][lbl] += 1

    print("\n=== manifest_music_v2 audit ===")
    print(f"total rows        : {len(rows)}  -> {out}")
    print(f"label balance     : {dict(fake_c)}")
    print(f"split balance     : {dict(split_c)}")
    print(f"per-generator     : {dict(gen_c)}")
    for sp in ("train", "val"):
        print(f"  split={sp:5s}    : {dict(split_gen[sp])}")
    val_fake_gens = sorted({str(r.get('generator')).lower() for r in rows
                            if r['split'] == 'val' and str(r.get('music_fake')) in ('1', '1.0')})
    print(f"UNSEEN val fake generators (held out from train): {val_fake_gens}")
    if fake_c.get("real", 0) == 0:
        print("  [WARN] no REAL music negatives — pass --real-music for an unbiased contrast.")
    if not any(g in VAL_GENS for g in gen_c):
        print("  [WARN] no held-out unseen generator present — add Stable Audio/Suno for a true unseen measurement.")


if __name__ == "__main__":
    main()
