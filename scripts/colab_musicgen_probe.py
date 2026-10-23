"""Validate AI-music generation (MusicGen) on Colab T4 + measure speed.
Run:  colab run --gpu T4 scripts/colab_musicgen_probe.py  (self-cleaning)
"""
import sys, time, numpy as np
sys.path.insert(0, "/content")

# self-contained (colab run sends only this file) — inline the generator
import torch, librosa
from transformers import AutoProcessor, MusicgenForConditionalGeneration

dev = "cuda"
t0 = time.time()
proc = AutoProcessor.from_pretrained("facebook/musicgen-small")
model = MusicgenForConditionalGeneration.from_pretrained("facebook/musicgen-small").to(dev).eval()
csr = model.config.audio_encoder.sampling_rate
print(f"musicgen loaded in {time.time()-t0:.0f}s | sr={csr}")

prompts = ["upbeat pop song with drums", "acoustic guitar folk", "electronic dance bass",
           "smooth jazz saxophone", "orchestral strings", "lo-fi hip hop beat",
           "rock electric guitar", "classical piano"]
t1 = time.time()
inp = proc(text=prompts, padding=True, return_tensors="pt").to(dev)
with torch.no_grad():
    audio = model.generate(**inp, max_new_tokens=200, do_sample=True, guidance_scale=3.0)  # ~4s
dt = time.time() - t1
a = audio.cpu().numpy()
print(f"generated {a.shape[0]} clips shape {a.shape} in {dt:.1f}s -> {a.shape[0]/dt:.2f} clip/s")
w = librosa.resample(a[0].squeeze().astype("float32"), orig_sr=csr, target_sr=16000)
print(f"clip0: 16k len {len(w)} ({len(w)/16000:.1f}s) rms {float(np.sqrt(np.mean(w**2))):.3f} finite {np.isfinite(w).all()}")
print(f"est: 64 clips ~ {64/(a.shape[0]/dt)/60:.1f} min")
print("MUSICGEN PROBE OK")
