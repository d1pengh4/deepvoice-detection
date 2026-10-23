"""Validate the resynthesis matched-pair data engine on Colab with REAL speech.
real speech -> EnCodec resynth (fake, identical content) -> 5-output manifest.
Run:  colab run --gpu T4 scripts/colab_datagen.py
Proves the biggest data lever (perfect matched pairs, zero channel/speaker bias).
"""
import time, numpy as np, torch, soundfile as sf, librosa, csv
from pathlib import Path

dev = "cuda"
SR = 16000
OUT = Path("/content/dv_data"); (OUT / "real").mkdir(parents=True, exist_ok=True); (OUT / "encodec").mkdir(parents=True, exist_ok=True)

# ---- real speech source (tiny, auth-free) ----
from datasets import load_dataset
ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
clips = []
for i, ex in enumerate(ds):
    a = ex["audio"]
    w = np.asarray(a["array"], dtype=np.float32)
    if a["sampling_rate"] != SR:
        w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
    clips.append((f"real_{i:04d}", w))
    if len(clips) >= 40:
        break
print(f"real clips: {len(clips)} | total {sum(len(w) for _,w in clips)/SR:.0f}s")

# ---- EnCodec resynth (neural codec artefact; content preserved) ----
from transformers import EncodecModel, AutoProcessor
model = EncodecModel.from_pretrained("facebook/encodec_24khz").to(dev).eval()
proc = AutoProcessor.from_pretrained("facebook/encodec_24khz")
CSR = proc.sampling_rate

def encodec_resynth(w, bw=6.0):
    x = librosa.resample(w, orig_sr=SR, target_sr=CSR)
    inp = proc(raw_audio=x, sampling_rate=CSR, return_tensors="pt")
    iv = inp["input_values"].to(dev); pm = inp.get("padding_mask")
    pm = pm.to(dev) if pm is not None else None
    with torch.no_grad():
        enc = model.encode(iv, pm, bandwidth=bw)
        dec = model.decode(enc.audio_codes, enc.audio_scales, pm)[0]
    out = dec.squeeze().detach().cpu().numpy().astype(np.float32)
    return librosa.resample(out, orig_sr=CSR, target_sr=SR)[:len(w)]

rows = []
t0 = time.time()
for cid, w in clips:
    rp = OUT / "real" / f"{cid}.wav"; sf.write(rp, w, SR)
    rows.append(dict(path=str(rp), label=0, has_voice=1, has_music=0, voice_fake=0, music_fake="",
                     source="real", generator="none", orig_id=cid, lang="en", sr=SR, dur=round(len(w)/SR,2), codec="", split="", notes="librispeech_dummy"))
    f = encodec_resynth(w)
    fp = OUT / "encodec" / f"{cid}.wav"; sf.write(fp, f, SR)
    rows.append(dict(path=str(fp), label=1, has_voice=1, has_music=0, voice_fake=1, music_fake="",
                     source="generated", generator="encodec", orig_id=cid, lang="en", sr=SR, dur=round(len(f)/SR,2), codec="encodec24k_bw6", split="", notes="matched_pair"))
dt = time.time() - t0
audio_s = sum(len(w) for _, w in clips) / SR
print(f"resynth {len(clips)} clips in {dt:.1f}s -> {audio_s/dt:.1f}x realtime")

# ---- manifest ----
mp = OUT / "manifest.csv"
with open(mp, "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); wr.writeheader(); wr.writerows(rows)
print(f"manifest: {len(rows)} rows -> {mp}")

# ---- validate matched pairs ----
import pandas as pd
df = pd.read_csv(mp)
print("label counts:", df["label"].value_counts().to_dict())
cid = clips[0][0]
r, _ = sf.read(OUT / "real" / f"{cid}.wav"); f, _ = sf.read(OUT / "encodec" / f"{cid}.wav")
n = min(len(r), len(f))
diff = float(np.sqrt(np.mean((r[:n] - f[:n]) ** 2)))
corr = float(np.corrcoef(r[:n], f[:n])[0, 1])
print(f"matched pair check: len_real={len(r)} len_fake={len(f)} rms_diff={diff:.4f} corr={corr:.3f} (high corr=content preserved, nonzero diff=artefact)")
print("DATAGEN OK")
