"""Batch-generate real AI music from a SECOND, held-out generator (Stable Audio Open)
for a GENUINE unseen-generator measurement on the music axis.

WHY this exists (docs/PROGRESS.md session 7-8, honest caveat):
  - Training the music detector only on resynthesis fakes did NOT generalize to real
    AI music (MUSIC-EER 0.16).
  - Adding MusicGen to *training* halved it (0.16 -> 0.09), BUT train+val were both
    MusicGen = partially in-distribution. The documented NEXT is a *different* AI-music
    generator held out to val, to measure true unseen generalization.
  - This script provides that second family. Default SPLIT="val" (HELD OUT) so the
    detector is trained on MusicGen+resynth and evaluated on Stable Audio Open.

Backend: diffusers StableAudioPipeline (stabilityai/stable-audio-open-1.0).
  - GATED model: accept the license on HF and export HF_TOKEN (with read access).
  - Alternative second family: ACE-Step (ACE-Step/ACE-Step-v1-3.5B) via the `acestep`
    package — swap the generate() body; the manifest/role is identical. Kept Stable
    Audio here because diffusers gives a stable, well-documented API.

  colab new -s music-gen --gpu L4
  colab upload -s music-gen scripts/colab_stableaudio_batch.py /content/sa_batch.py
  echo 'cd /content && HF_TOKEN=... N_SONGS=200 nohup python -u sa_batch.py > sa.log 2>&1 &' \
      | colab console -s music-gen
  # poll:  echo 'cat /content/stableaudio_out/result.json' | colab console -s music-gen
  # fetch: colab download -s music-gen /content/stableaudio_out ./data/generated/stableaudio

Needs: pip install -q diffusers>=0.27 (usually present on Colab; installs cleanly,
pure-python, does NOT touch torch/torchaudio). Robust: never crashes on a single failure.
"""
import os, sys, json, time, csv, gc
from pathlib import Path

import numpy as np

SR = 16000
FIELDS = ["path", "label", "has_voice", "has_music", "voice_fake", "music_fake",
          "source", "generator", "orig_id", "lang", "sr", "dur", "codec", "split", "notes"]

N_SONGS   = int(os.environ.get("N_SONGS", "200"))
DUR_S     = float(os.environ.get("DUR_S", "4.0"))
STEPS     = int(os.environ.get("STEPS", "100"))
HF_ID     = os.environ.get("SA_MODEL", "stabilityai/stable-audio-open-1.0")
SEED0     = int(os.environ.get("SEED", "0"))
SPLIT_TAG = os.environ.get("SPLIT", "val")   # HELD OUT by default (unseen-generator eval)

OUT = Path(os.environ.get("OUT_DIR", "/content/stableaudio_out"))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
state = {"stage": "start", "n_target": N_SONGS, "model": HF_ID, "done": 0, "failures": 0}


def save():
    RESULT.write_text(json.dumps(state, indent=2))


def log(msg):
    print(msg, flush=True)
    state["stage"] = msg
    save()


# same diversity axes as MusicGen so the ONLY intended shift is the generator family
GENRES = [
    "pop", "rock", "electronic dance", "hip hop", "lo-fi hip hop", "smooth jazz",
    "classical", "orchestral cinematic", "acoustic folk", "reggae", "funk", "soul",
    "ambient", "techno", "house", "drum and bass", "country", "blues", "metal",
    "synthwave", "trap", "bossa nova", "traditional korean gugak", "k-pop", "r&b",
]
MOODS = [
    "upbeat and energetic", "melancholic and slow", "dreamy and atmospheric",
    "dark and intense", "warm and nostalgic", "bright and cheerful",
    "epic and dramatic", "chill and relaxed", "aggressive and driving", "romantic",
]
INSTRUMENTS = [
    "with heavy bass and drums", "featuring electric guitar", "with piano melody",
    "with saxophone solo", "with synth pads", "with string section",
    "with acoustic guitar", "with brass section", "with 808 drums", "instrumental",
]


def make_prompt(rng):
    g = GENRES[int(rng.integers(len(GENRES)))]
    m = MOODS[int(rng.integers(len(MOODS)))]
    ins = INSTRUMENTS[int(rng.integers(len(INSTRUMENTS)))]
    return f"{m} {g} music {ins}"


def main():
    save()
    import torch, librosa, soundfile as sf
    from diffusers import StableAudioPipeline

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    t0 = time.time()
    log(f"loading {HF_ID} on {dev} ({dtype})")
    pipe = StableAudioPipeline.from_pretrained(HF_ID, torch_dtype=dtype)
    pipe = pipe.to(dev)
    model_sr = int(pipe.vae.sampling_rate)  # 44100
    log(f"loaded in {time.time()-t0:.0f}s | model_sr={model_sr}")

    rng = np.random.default_rng(SEED0)
    rows = []
    idx = 0
    while idx < N_SONGS:
        pr = make_prompt(rng)
        gen = torch.Generator(dev).manual_seed(SEED0 + idx)
        try:
            out = pipe(
                prompt=pr,
                negative_prompt="low quality, distorted",
                num_inference_steps=STEPS,
                audio_end_in_s=DUR_S,
                num_waveforms_per_prompt=1,
                generator=gen,
            )
            wav = out.audios[0].to(torch.float32).cpu().numpy()  # (channels, T) @ model_sr
        except RuntimeError as e:
            state["failures"] += 1
            log(f"clip@{idx} failed ({str(e)[:60]}); free + skip")
            torch.cuda.empty_cache(); gc.collect()
            idx += 1
            continue

        if wav.ndim > 1:
            wav = wav.mean(0)  # to mono
        w = librosa.resample(wav.astype(np.float32), orig_sr=model_sr, target_sr=SR)
        peak = np.abs(w).max() + 1e-9
        if not np.isfinite(w).all() or peak < 1e-4:
            state["failures"] += 1
            idx += 1
            continue
        w = (w / peak * 0.97).astype(np.float32)
        name = f"sa_{idx:05d}"
        fp = OUT / f"{name}.wav"
        sf.write(fp, w, SR)
        r = {k: "" for k in FIELDS}
        r.update(path=str(fp), label=1, has_voice=0, has_music=1, voice_fake="",
                 music_fake=1, source="generated", generator="stableaudio",
                 orig_id=name, lang="none", sr=SR, dur=round(len(w) / SR, 2),
                 codec="", split=SPLIT_TAG, notes=f"ai_music_unseen|{pr}")
        rows.append(r)
        idx += 1
        state["done"] = len(rows)
        if len(rows) % 10 == 0:
            log(f"generated {len(rows)}/{N_SONGS} ({len(rows)/max(time.time()-t0,1):.2f} clip/s)")
        save()

    mpath = OUT / "manifest_stableaudio.csv"
    with open(mpath, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    state["stage"] = "done"
    state["manifest"] = str(mpath)
    state["done"] = len(rows)
    save()
    print(f"STABLEAUDIO BATCH DONE: {len(rows)} clips -> {mpath} (failures={state['failures']})",
          flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state["stage"] = "fatal"
        state["error"] = str(e)[:200]
        save()
        raise
