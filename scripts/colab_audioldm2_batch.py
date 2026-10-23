"""Batch-generate real AI music from a THIRD, held-out generator family (AudioLDM2)
for a GENUINE unseen-generator measurement on the music axis.

WHY AudioLDM2 (vs MusicGen / Stable Audio):
  - MusicGen  = autoregressive neural-codec (EnCodec) LM  -> TRAIN family
  - AudioLDM2 = latent-diffusion + vocoder (mel -> HiFi-GAN) -> a DIFFERENT artefact
    family, fully OPEN (cvssp/audioldm2-music, no gating, no token needed).
  - Native output is 16 kHz mono -> perfect domain match to the 4.04s / 16k comp segment.

Backend: diffusers AudioLDM2Pipeline. Pure diffusers API; does NOT touch torch/torchaudio.

  colab upload -s music-gen scripts/colab_audioldm2_batch.py /content/aldm2_batch.py
  echo 'cd /content && N_SONGS=150 nohup python -u aldm2_batch.py > aldm2.log 2>&1 &' \
      | colab console -s music-gen
  # poll:  cat /content/audioldm2_out/result.json
  # fetch: colab download -s music-gen /content/audioldm2_out ./data/generated/audioldm2

Writes: /content/audioldm2_out/*.wav + manifest_audioldm2.csv + result.json.
Manifest schema matches src/data/build_dataset.py FIELDS exactly. Never crashes on a
single failure. Default SPLIT="val" (HELD OUT unseen family).
"""
import os, json, time, csv, gc
from pathlib import Path
import numpy as np

SR = 16000
FIELDS = ["path", "label", "has_voice", "has_music", "voice_fake", "music_fake",
          "source", "generator", "orig_id", "lang", "sr", "dur", "codec", "split", "notes"]

N_SONGS   = int(os.environ.get("N_SONGS", "150"))
DUR_S     = float(os.environ.get("DUR_S", "4.0"))
STEPS     = int(os.environ.get("STEPS", "150"))
HF_ID     = os.environ.get("ALDM2_MODEL", "cvssp/audioldm2-music")
SEED0     = int(os.environ.get("SEED", "0"))
SPLIT_TAG = os.environ.get("SPLIT", "val")   # HELD OUT (unseen-generator eval)

OUT = Path(os.environ.get("OUT_DIR", "/content/audioldm2_out"))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
state = {"stage": "start", "n_target": N_SONGS, "model": HF_ID, "done": 0, "failures": 0}


def save():
    RESULT.write_text(json.dumps(state, indent=2))


def log(msg):
    print(msg, flush=True)
    state["stage"] = msg
    save()


# same diversity axes as MusicGen/StableAudio so the ONLY intended shift = generator family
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
    from diffusers import AudioLDM2Pipeline

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    t0 = time.time()
    log(f"loading {HF_ID} on {dev} ({dtype})")
    pipe = AudioLDM2Pipeline.from_pretrained(HF_ID, torch_dtype=dtype)
    pipe = pipe.to(dev)
    # transformers 5.x removed generation helpers from base GPT2Model; diffusers 0.40's
    # AudioLDM2 pipeline still calls language_model._update_model_kwargs_for_generation.
    # Rebind it from GenerationMixin onto the instance so the internal LM loop works.
    if not hasattr(pipe.language_model, "_update_model_kwargs_for_generation"):
        import types
        from transformers.generation.utils import GenerationMixin
        pipe.language_model._update_model_kwargs_for_generation = types.MethodType(
            GenerationMixin._update_model_kwargs_for_generation, pipe.language_model)
        log("patched language_model._update_model_kwargs_for_generation")
    try:
        model_sr = int(pipe.vocoder.config.sampling_rate)  # 16000
    except Exception:
        model_sr = 16000
    log(f"loaded in {time.time()-t0:.0f}s | model_sr={model_sr}")

    rng = np.random.default_rng(SEED0)
    rows = []
    idx = 0
    while idx < N_SONGS:
        pr = make_prompt(rng)
        gen = torch.Generator(dev).manual_seed(SEED0 + idx)
        try:
            out = pipe(
                pr,
                negative_prompt="low quality, distorted, noise",
                num_inference_steps=STEPS,
                audio_length_in_s=DUR_S,
                num_waveforms_per_prompt=1,
                generator=gen,
            )
            wav = np.asarray(out.audios[0], dtype=np.float32)  # (T,) @ model_sr
        except RuntimeError as e:
            state["failures"] += 1
            log(f"clip@{idx} failed ({str(e)[:60]}); free + skip")
            torch.cuda.empty_cache(); gc.collect()
            idx += 1
            continue

        if wav.ndim > 1:
            wav = wav.mean(0)
        if model_sr != SR:
            wav = librosa.resample(wav, orig_sr=model_sr, target_sr=SR)
        peak = np.abs(wav).max() + 1e-9
        rms = float(np.sqrt(np.mean(wav ** 2)))
        if not np.isfinite(wav).all() or peak < 1e-4 or rms < 1e-5:
            state["failures"] += 1
            idx += 1
            continue
        w = (wav / peak * 0.97).astype(np.float32)
        name = f"aldm2_{idx:05d}"
        fp = OUT / f"{name}.wav"
        sf.write(fp, w, SR)
        r = {k: "" for k in FIELDS}
        r.update(path=str(fp), label=1, has_voice=0, has_music=1, voice_fake="",
                 music_fake=1, source="generated", generator="audioldm2",
                 orig_id=name, lang="none", sr=SR, dur=round(len(w) / SR, 2),
                 codec="", split=SPLIT_TAG, notes=f"ai_music_unseen|{pr}")
        rows.append(r)
        idx += 1
        state["done"] = len(rows)
        if len(rows) % 10 == 0:
            log(f"generated {len(rows)}/{N_SONGS} ({len(rows)/max(time.time()-t0,1):.2f} clip/s)")
        save()

    mpath = OUT / "manifest_audioldm2.csv"
    with open(mpath, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    state["stage"] = "done"
    state["manifest"] = str(mpath)
    state["done"] = len(rows)
    save()
    print(f"AUDIOLDM2 BATCH DONE: {len(rows)} clips -> {mpath} (failures={state['failures']})",
          flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state["stage"] = "fatal"
        state["error"] = str(e)[:200]
        save()
        raise
