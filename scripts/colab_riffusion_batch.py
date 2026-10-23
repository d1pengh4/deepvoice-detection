"""Batch-generate AI music from Riffusion (riffusion/riffusion-model-v1) for multi-generator
LOFO on the music axis. Riffusion = a Stable-Diffusion image model that paints MEL-SPECTROGRAM
images from text; audio is reconstructed by mel-inversion + Griffin-Lim. This is a VERY different
artifact family from MusicGen (AR codec) and AudioLDM1/2 (latent-diffusion + HiFiGAN vocoder):
the diffusion happens in image space and the phase comes from Griffin-Lim.

Backend: diffusers StableDiffusionPipeline (image) + librosa (mel->stft, griffinlim).
No `riffusion` pip package needed (avoids torch/diffusers version conflicts); the spectrogram
params below match riffusion's SpectrogramParams defaults.

  colab upload -s music-gen2 scripts/colab_riffusion_batch.py /content/riff_batch.py
  echo 'cd /content && HF_TOKEN=... N_SONGS=150 nohup python -u riff_batch.py > riff.log 2>&1 &' \
      | colab console -s music-gen2

Writes: /content/riffusion_out/*.wav + manifest_riffusion.csv + result.json.
Default SPLIT="train" (extra family for multi-gen LOFO training).
"""
import os, json, time, csv, gc
from pathlib import Path
import numpy as np

SR = 16000
FIELDS = ["path", "label", "has_voice", "has_music", "voice_fake", "music_fake",
          "source", "generator", "orig_id", "lang", "sr", "dur", "codec", "split", "notes"]

N_SONGS   = int(os.environ.get("N_SONGS", "150"))
DUR_S     = float(os.environ.get("DUR_S", "4.0"))
STEPS     = int(os.environ.get("STEPS", "50"))
BATCH     = int(os.environ.get("BATCH", "4"))
HF_ID     = os.environ.get("RIFF_MODEL", "riffusion/riffusion-model-v1")
SEED0     = int(os.environ.get("SEED", "0"))
SPLIT_TAG = os.environ.get("SPLIT", "train")

# Mel-inversion params. NOTE: riffusion's true SpectrogramParams use n_fft=17640, which
# makes Griffin-Lim (32 iters of STFT/ISTFT over that window) unusably slow — even on GPU
# it blew past a 300s/2-clip budget and the librosa CPU path silently crashed. Exact
# riffusion calibration is unnecessary: we only need riffusion-diffusion-image-derived
# MUSIC as a distinct fake artefact family. So we treat the 512x512 image as a 512-bin mel
# spectrogram and invert with a fast power-of-2 FFT. Structure (=music) is preserved; the
# artefact is still the riffusion image->griffinlim family.
SR_R      = 44100      # interpret time axis at this rate, then resample to 16k
N_FFT     = 2048       # power-of-2 -> fast FFT
HOP       = 512
N_MELS    = 512        # = image height (freq bins painted by riffusion)
F_MAX     = 10000
POWER_FLIP = 0.25
GL_ITERS  = int(os.environ.get("GL_ITERS", "32"))

OUT = Path(os.environ.get("OUT_DIR", "/content/riffusion_out"))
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


def image_to_audio(img, librosa, dbg=None):
    """Riffusion image (mel-spectrogram painting) -> waveform, fast path.

    The absolute mel magnitude is irrelevant (final wav is peak-normalised), so we work in
    a RELATIVE 0..1 range and only expand dynamic range via the power law (avoids the old
    (30e6)**4~1e30 blow-up that fed the inverse an ill-conditioned matrix -> silence/NaN).
    Inversion uses librosa.mel_to_audio at n_fft=2048 (power-of-2) -> a few seconds/clip."""
    data = np.asarray(img).astype(np.float32)
    if data.ndim == 3:
        data = data[:, :, 0]            # single channel (mono)
    data = data[::-1, :]                # flip vertical -> row0 = low freq
    data = 255.0 - data                 # invert brightness (riffusion: dark=loud)
    data = np.clip(data, 0.0, 255.0) / 255.0            # -> 0..1 (relative)
    if dbg is not None:
        raw = np.asarray(img)
        dbg["img_lo"] = float(raw[..., 0].min()) if raw.ndim == 3 else float(raw.min())
        dbg["img_hi"] = float(raw[..., 0].max()) if raw.ndim == 3 else float(raw.max())
        dbg["rel_mean"] = float(data.mean())
    mel = np.power(data, 1.0 / POWER_FLIP)              # expand dyn-range (n_mels, T)
    mel = (mel * 1.0e3).astype(np.float32)             # moderate magnitude
    y = librosa.feature.inverse.mel_to_audio(
        mel, sr=SR_R, n_fft=N_FFT, hop_length=HOP, fmax=F_MAX, power=2.0, n_iter=GL_ITERS)
    return y.astype(np.float32)


def main():
    save()
    import torch, librosa, soundfile as sf
    from diffusers import StableDiffusionPipeline

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # fp32 on purpose: fp16 SD1.5 frequently emits NaN -> all-black/white images ->
    # constant spectrogram -> SILENCE (the previous run's 0-clip failure mode). L4 has
    # room for fp32 SD1.5 (~5GB). Override with RIFF_FP16=1 only if VRAM-constrained.
    use_fp16 = os.environ.get("RIFF_FP16", "0") == "1" and dev == "cuda"
    dtype = torch.float16 if use_fp16 else torch.float32
    t0 = time.time()
    log(f"loading {HF_ID} on {dev} ({dtype})")
    pipe = StableDiffusionPipeline.from_pretrained(HF_ID, torch_dtype=dtype, safety_checker=None)
    pipe = pipe.to(dev)
    pipe.set_progress_bar_config(disable=True)
    log(f"loaded in {time.time()-t0:.0f}s")

    rng = np.random.default_rng(SEED0)
    rows = []
    idx = 0
    seg = int(DUR_S * SR)
    while idx < N_SONGS:
        b = min(BATCH, N_SONGS - idx)
        prompts = [make_prompt(rng) for _ in range(b)]
        gens = [torch.Generator(dev).manual_seed(SEED0 + idx + j) for j in range(b)]
        try:
            imgs = pipe(prompts, negative_prompt=["low quality, distorted"] * b,
                        num_inference_steps=STEPS, width=512, height=512,
                        generator=gens).images
        except RuntimeError as e:
            state["failures"] += 1
            log(f"batch@{idx} failed ({str(e)[:60]}); free + skip")
            torch.cuda.empty_cache(); gc.collect()
            idx += b
            continue
        for img, pr in zip(imgs, prompts):
            dbg = {} if idx < BATCH else None   # diagnose the first batch
            try:
                y = image_to_audio(img, librosa, dbg=dbg)
                y = librosa.resample(y, orig_sr=SR_R, target_sr=SR)
            except Exception as e:
                state["failures"] += 1
                log(f"convert@{idx} failed: {str(e)[:80]}")
                continue
            if dbg is not None:
                dbg["y_peak"] = float(np.abs(y).max()) if y.size else 0.0
                log(f"DBG idx={idx} img[{dbg.get('img_lo')},{dbg.get('img_hi')}] "
                    f"rel_mean={dbg.get('rel_mean'):.4f} y_peak={dbg['y_peak']:.5f}")
            if len(y) >= seg:
                y = y[:seg]
            peak = float(np.abs(y).max()) + 1e-9
            rms = float(np.sqrt(np.mean(y ** 2)))
            if not np.isfinite(y).all() or peak < 1e-4 or rms < 1e-5:
                state["failures"] += 1
                continue
            w = (y / peak * 0.97).astype(np.float32)
            name = f"riff_{idx:05d}"
            fp = OUT / f"{name}.wav"
            sf.write(fp, w, SR)
            r = {k: "" for k in FIELDS}
            r.update(path=str(fp), label=1, has_voice=0, has_music=1, voice_fake="",
                     music_fake=1, source="generated", generator="riffusion",
                     orig_id=name, lang="none", sr=SR, dur=round(len(w) / SR, 2),
                     codec="", split=SPLIT_TAG, notes=f"ai_music|{pr}")
            rows.append(r)
            idx += 1
            if idx >= N_SONGS:
                break
        state["done"] = len(rows)
        if len(rows) and len(rows) % 20 < BATCH:
            log(f"generated {len(rows)}/{N_SONGS} ({len(rows)/max(time.time()-t0,1):.2f} clip/s)")
        save()

    mpath = OUT / "manifest_riffusion.csv"
    with open(mpath, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=FIELDS)
        wr.writeheader()
        wr.writerows(rows)
    state["stage"] = "done"; state["manifest"] = str(mpath); state["done"] = len(rows)
    save()
    print(f"RIFFUSION BATCH DONE: {len(rows)} clips -> {mpath} (failures={state['failures']})", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        state["stage"] = "fatal"; state["error"] = str(e)[:200]; save(); raise
