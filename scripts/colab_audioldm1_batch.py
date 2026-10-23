"""Batch-generate AI music from AudioLDM v1 (a DISTINCT generator from AudioLDM2/MusicGen)
for multi-generator LOFO training on the music axis.

Family: AudioLDM v1 = CLAP-conditioned latent diffusion + HiFi-GAN vocoder. Different
checkpoint/architecture from AudioLDM2 (GPT2+T5+CLAP) and MusicGen (AR neural-codec LM).
diffusers AudioLDMPipeline is clean and does NOT hit the GPT2 generation-helper bug of v2.
Native output 16 kHz mono -> perfect domain match to the 4.04s / 16k comp segment.

  colab upload -s music-gen2 scripts/colab_audioldm1_batch.py /content/aldm1_batch.py
  echo 'cd /content && HF_TOKEN=... N_SONGS=150 nohup python -u aldm1_batch.py > aldm1.log 2>&1 &' \
      | colab console -s music-gen2

Writes: /content/audioldm1_out/*.wav + manifest_audioldm1.csv + result.json.
"""
import os, json, time, csv, gc
from pathlib import Path
import numpy as np

SR = 16000
FIELDS = ["path", "label", "has_voice", "has_music", "voice_fake", "music_fake",
          "source", "generator", "orig_id", "lang", "sr", "dur", "codec", "split", "notes"]

N_SONGS   = int(os.environ.get("N_SONGS", "150"))
DUR_S     = float(os.environ.get("DUR_S", "4.0"))
STEPS     = int(os.environ.get("STEPS", "120"))
HF_ID     = os.environ.get("ALDM1_MODEL", "cvssp/audioldm-m-full")
SEED0     = int(os.environ.get("SEED", "0"))
SPLIT_TAG = os.environ.get("SPLIT", "train")   # additional TRAIN family for multi-gen LOFO

OUT = Path(os.environ.get("OUT_DIR", "/content/audioldm1_out"))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
state = {"stage": "start", "n_target": N_SONGS, "model": HF_ID, "done": 0, "failures": 0}


def save():
    RESULT.write_text(json.dumps(state, indent=2))


def log(msg):
    print(msg, flush=True)
    state["stage"] = msg
    save()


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
    from diffusers import AudioLDMPipeline

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if dev == "cuda" else torch.float32
    t0 = time.time()
    log(f"loading {HF_ID} on {dev} ({dtype})")
    pipe = AudioLDMPipeline.from_pretrained(HF_ID, torch_dtype=dtype).to(dev)
    try:
        model_sr = int(pipe.vocoder.config.sampling_rate)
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
            out = pipe(pr, negative_prompt="low quality, distorted, noise",
                       num_inference_steps=STEPS, audio_length_in_s=DUR_S,
                       num_waveforms_per_prompt=1, generator=gen)
            wav = np.asarray(out.audios[0], dtype=np.float32)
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
        peak = float(np.abs(wav).max()) + 1e-9
        rms = float(np.sqrt(np.mean(wav ** 2)))
        if not np.isfinite(wav).all() or peak < 1e-4 or rms < 1e-5:
            state["failures"] += 1
            idx += 1
            continue
        w = (wav / peak * 0.97).astype(np.float32)
        name = f"aldm1_{idx:05d}"
        fp = OUT / f"{name}.wav"
        sf.write(fp, w, SR)
        r = {k: "" for k in FIELDS}
        r.update(path=str(fp), label=1, has_voice=0, has_music=1, voice_fake="",
                 music_fake=1, source="generated", generator="audioldm1",
                 orig_id=name, lang="none", sr=SR, dur=round(len(w) / SR, 2),
                 codec="", split=SPLIT_TAG, notes=f"ai_music|{pr}")
        rows.append(r)
        idx += 1
        state["done"] = len(rows)
        if len(rows) % 10 == 0:
            log(f"generated {len(rows)}/{N_SONGS} ({len(rows)/max(time.time()-t0,1):.2f} clip/s)")
        save()

    mpath = OUT / "manifest_audioldm1.csv"
    with open(mpath, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    state["stage"] = "done"; state["manifest"] = str(mpath); state["done"] = len(rows)
    save()
    print(f"AUDIOLDM1 BATCH DONE: {len(rows)} clips -> {mpath} (failures={state['failures']})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state["stage"] = "fatal"; state["error"] = str(e)[:200]; save(); raise
