"""Build REAL music negatives (music_fake=0) segmented to the competition domain
(4.04s / 16 kHz mono) with the SAME post-processing as the AI-music fakes, so the
detector can't exploit a trivial real/fake shortcut (bias control).

Source: an OPEN (ungated) HF music dataset with real human-made audio. Tries a
prioritized list and uses the first that loads with an audio column. Default:
GTZAN (marsyas/gtzan, 1000 x 30s across 10 genres) -> thousands of 4s segments.

Post-processing MATCHES the fake generators exactly:
  - mono, resample to 16 kHz
  - cut into consecutive DUR_S (=4.0s) non-overlapping segments
  - drop silence (peak<1e-4 or rms<1e-5)
  - peak-normalize to 0.97   (identical to musicgen/stableaudio/audioldm2 scripts)
  - NO codec / NO added noise (channel aug is applied identically to real+fake at train)

  colab upload -s music-gen scripts/colab_real_music_batch.py /content/real_batch.py
  echo 'cd /content && N_CLIPS=600 nohup python -u real_batch.py > real.log 2>&1 &' \
      | colab console -s music-gen
  # fetch: colab download -s music-gen /content/real_music_out ./data/generated/real_music

Writes: /content/real_music_out/*.wav + manifest_real_music.csv + result.json.
"""
import os, json, time, csv
from pathlib import Path
import numpy as np

SR = 16000
FIELDS = ["path", "label", "has_voice", "has_music", "voice_fake", "music_fake",
          "source", "generator", "orig_id", "lang", "sr", "dur", "codec", "split", "notes"]

N_CLIPS    = int(os.environ.get("N_CLIPS", "600"))
DUR_S      = float(os.environ.get("DUR_S", "4.0"))
PER_TRACK  = int(os.environ.get("PER_TRACK", "3"))   # segments taken per source track
TRACK_OFFSET = int(os.environ.get("TRACK_OFFSET", "0"))  # skip first K tracks (expansion: new source tracks)
NAME_OFFSET  = int(os.environ.get("NAME_OFFSET", "0"))   # filename index offset (avoid collision on merge)
SEG        = int(DUR_S * SR)
DATASETS   = os.environ.get("REAL_DATASETS", "marsyas/gtzan,lewtun/music_genres").split(",")

OUT = Path(os.environ.get("OUT_DIR", "/content/real_music_out"))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
state = {"stage": "start", "n_target": N_CLIPS, "source": None, "done": 0, "skipped_silence": 0}


def save():
    RESULT.write_text(json.dumps(state, indent=2))


def log(msg):
    print(msg, flush=True)
    state["stage"] = msg
    save()


def find_audio_col(ds):
    from datasets import Audio
    for name, feat in ds.features.items():
        if isinstance(feat, Audio):
            return name
    # fallback: a column literally named 'audio'
    return "audio" if "audio" in ds.features else None


def load_first_working():
    from datasets import load_dataset, Audio
    for did in DATASETS:
        did = did.strip()
        if not did:
            continue
        for split in ("train", "test", "validation", "all"):
            try:
                log(f"trying dataset {did} split={split}")
                ds = load_dataset(did, split=split, trust_remote_code=True)
                col = find_audio_col(ds)
                if col is None:
                    log(f"  no audio column in {did}/{split}; skip")
                    continue
                ds = ds.cast_column(col, Audio(sampling_rate=SR))
                log(f"  OK {did}/{split}: {len(ds)} tracks, audio col='{col}'")
                state["source"] = f"{did}/{split}"
                save()
                return ds, col, did
            except Exception as e:
                log(f"  failed {did}/{split}: {str(e)[:80]}")
                continue
    raise RuntimeError("no working real-music dataset found")


def main():
    save()
    import soundfile as sf
    ds, col, did = load_first_working()

    rows = []
    n = 0
    for ti in range(TRACK_OFFSET, len(ds)):
        if n >= N_CLIPS:
            break
        try:
            ex = ds[ti]
            a = ex[col]
            wav = np.asarray(a["array"], dtype=np.float32)
            sr = int(a["sampling_rate"])
        except Exception as e:
            continue
        if sr != SR and wav.size:
            import librosa
            wav = librosa.resample(wav, orig_sr=sr, target_sr=SR)
        if wav.ndim > 1:
            wav = wav.mean(-1) if wav.shape[-1] <= 2 else wav.mean(0)
        # consecutive non-overlapping 4s segments, up to PER_TRACK per track
        taken = 0
        for start in range(0, len(wav) - SEG + 1, SEG):
            if n >= N_CLIPS or taken >= PER_TRACK:
                break
            seg = wav[start:start + SEG]
            peak = float(np.abs(seg).max()) + 1e-9
            rms = float(np.sqrt(np.mean(seg ** 2)))
            if not np.isfinite(seg).all() or peak < 1e-4 or rms < 1e-5:
                state["skipped_silence"] += 1
                continue
            w = (seg / peak * 0.97).astype(np.float32)
            name = f"real_{n + NAME_OFFSET:05d}"
            fp = OUT / f"{name}.wav"
            sf.write(fp, w, SR)
            r = {k: "" for k in FIELDS}
            r.update(path=str(fp), label=0, has_voice=0, has_music=1, voice_fake="",
                     music_fake=0, source="real", generator="none",
                     orig_id=f"{did.replace('/','_')}_{ti}_{start//SEG}", lang="none",
                     sr=SR, dur=round(len(w) / SR, 2), codec="", split="",
                     notes=f"real_music|{did}")
            rows.append(r)
            n += 1
            taken += 1
        state["done"] = n
        if n % 25 == 0 and taken:
            log(f"segmented {n}/{N_CLIPS} real clips")
        save()

    mpath = OUT / "manifest_real_music.csv"
    with open(mpath, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    state["stage"] = "done"
    state["manifest"] = str(mpath)
    state["done"] = n
    save()
    print(f"REAL MUSIC BATCH DONE: {n} clips -> {mpath} "
          f"(silence_skipped={state['skipped_silence']}, source={state['source']})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state["stage"] = "fatal"
        state["error"] = str(e)[:200]
        save()
        raise
