"""Batch-generate real AI music (MusicGen) as MUSIC_FAKE data — the competition's
27% axis and the baseline's blind spot (DF-Arena is a speech model, never saw AI music).

This is a STANDALONE batch generator (decoupled from training) so we can build a large,
diverse AI-music corpus once and reuse it across many training runs. Robust to the
colab-exec reply timeout: run via nohup on the VM and poll /content/musicgen_out/result.json.

  colab new -s music-gen --gpu L4
  colab upload -s music-gen scripts/colab_musicgen_batch.py /content/musicgen_batch.py
  echo 'cd /content && HF_TOKEN=... N_SONGS=500 nohup python -u musicgen_batch.py > mg.log 2>&1 &' \
      | colab console -s music-gen
  # poll:  echo 'cat /content/musicgen_out/result.json' | colab console -s music-gen
  # fetch: colab download -s music-gen /content/musicgen_out ./data/generated/musicgen

Writes: /content/musicgen_out/*.wav  +  manifest_musicgen.csv  +  result.json (progress).
Manifest schema matches src/data/build_dataset.py FIELDS exactly so it merges cleanly.

OOM-safe: small batches (default 4). Never crashes the whole run on a single failure.
Uses do_sample + per-clip seed so every clip is distinct and reproducible.
"""
import os, sys, json, time, csv, gc
from pathlib import Path

import numpy as np

SR = 16000
FIELDS = ["path", "label", "has_voice", "has_music", "voice_fake", "music_fake",
          "source", "generator", "orig_id", "lang", "sr", "dur", "codec", "split", "notes"]

N_SONGS   = int(os.environ.get("N_SONGS", "500"))
BATCH     = int(os.environ.get("BATCH", "4"))          # keep small: MusicGen is VRAM-heavy
DUR_S     = float(os.environ.get("DUR_S", "4.0"))      # test clips are 4s segments
HF_ID     = os.environ.get("MG_MODEL", "facebook/musicgen-small")  # -medium for more diversity
SEED0     = int(os.environ.get("SEED", "0"))
SPLIT_TAG = os.environ.get("SPLIT", "train")           # this whole corpus goes to train by default

OUT = Path(os.environ.get("OUT_DIR", "/content/musicgen_out"))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
state = {"stage": "start", "n_target": N_SONGS, "model": HF_ID, "done": 0, "failures": 0}


def save():
    RESULT.write_text(json.dumps(state, indent=2))


def log(msg):
    print(msg, flush=True)
    state["stage"] = msg
    save()


# --- diversity: genre x mood x instrumentation, sampled independently per clip ---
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
    "with acoustic guitar", "with brass section", "with gayageum and janggu",
    "with 808 drums", "a cappella style vocals", "instrumental only",
]


def make_prompt(rng):
    g = GENRES[int(rng.integers(len(GENRES)))]
    m = MOODS[int(rng.integers(len(MOODS)))]
    ins = INSTRUMENTS[int(rng.integers(len(INSTRUMENTS)))]
    return f"{m} {g} music {ins}"


def main():
    save()
    import torch, librosa
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    log(f"loading {HF_ID} on {dev}")
    proc = AutoProcessor.from_pretrained(HF_ID)
    model = MusicgenForConditionalGeneration.from_pretrained(HF_ID).to(dev).eval()
    csr = model.config.audio_encoder.sampling_rate  # 32000
    max_new = int(DUR_S * 50)  # MusicGen frame rate ~50 tok/s
    log(f"loaded in {time.time()-t0:.0f}s | csr={csr} | max_new_tokens={max_new}")

    rng = np.random.default_rng(SEED0)
    rows = []
    idx = 0
    while idx < N_SONGS:
        b = min(BATCH, N_SONGS - idx)
        prompts = [make_prompt(rng) for _ in range(b)]
        # deterministic per-batch seed for reproducibility
        torch.manual_seed(SEED0 + idx)
        try:
            inputs = proc(text=prompts, padding=True, return_tensors="pt").to(dev)
            with torch.no_grad():
                audio = model.generate(**inputs, max_new_tokens=max_new,
                                       do_sample=True, guidance_scale=3.0)
            audio = audio.cpu().numpy()  # (b, 1, T) @ csr
        except RuntimeError as e:
            # OOM or transient — halve batch and retry once, else skip this chunk
            state["failures"] += 1
            log(f"batch@{idx} failed ({str(e)[:60]}); freeing + retry b=1")
            torch.cuda.empty_cache(); gc.collect()
            try:
                inputs = proc(text=prompts[:1], padding=True, return_tensors="pt").to(dev)
                with torch.no_grad():
                    audio = model.generate(**inputs, max_new_tokens=max_new,
                                           do_sample=True, guidance_scale=3.0)
                audio = audio.cpu().numpy()
                prompts = prompts[:1]
            except Exception as e2:
                state["failures"] += 1
                log(f"retry failed ({str(e2)[:60]}); skipping chunk")
                torch.cuda.empty_cache(); gc.collect()
                idx += b
                continue

        for a, pr in zip(audio, prompts):
            w = a.squeeze().astype(np.float32)
            w = librosa.resample(w, orig_sr=csr, target_sr=SR)
            peak = np.abs(w).max() + 1e-9
            if not np.isfinite(w).all() or peak < 1e-4:
                state["failures"] += 1
                continue
            w = (w / peak * 0.97).astype(np.float32)
            name = f"mg_{idx:05d}"
            fp = OUT / f"{name}.wav"
            import soundfile as sf
            sf.write(fp, w, SR)
            r = {k: "" for k in FIELDS}
            r.update(path=str(fp), label=1, has_voice=0, has_music=1, voice_fake="",
                     music_fake=1, source="generated", generator="musicgen",
                     orig_id=name, lang="none", sr=SR, dur=round(len(w) / SR, 2),
                     codec="", split=SPLIT_TAG, notes=f"ai_music|{pr}")
            rows.append(r)
            idx += 1
            if idx >= N_SONGS:
                break

        state["done"] = len(rows)
        if len(rows) % 20 < BATCH:
            log(f"generated {len(rows)}/{N_SONGS} ({(len(rows))/max(time.time()-t0,1):.2f} clip/s)")
        save()

    mpath = OUT / "manifest_musicgen.csv"
    with open(mpath, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    state["stage"] = "done"
    state["manifest"] = str(mpath)
    state["done"] = len(rows)
    save()
    print(f"MUSICGEN BATCH DONE: {len(rows)} clips -> {mpath} (failures={state['failures']})",
          flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state["stage"] = "fatal"
        state["error"] = str(e)[:200]
        save()
        raise
