"""THE key diagnostic: does DF-Arena break under real communication-environment degradation?

The competition test explicitly includes phone-channel audio, MP3/FLAC compression and
real-world transformations. DF-Arena scores EER 0.0 on our CLEAN synthetic deepfakes, yet
the baseline gets only 0.66 ADS on the real test — the gap is almost certainly degradation
robustness. If DF-Arena's EER jumps under narrowband/µ-law/MP3/noise, then the winning
recipe (channel/codec augmentation training) is confirmed and the 0.8 path is open.

real = librispeech; fake = VITS-en (DF-Arena scores these 0.0 when clean). We re-score both
under each degradation and report DF-Arena EER per condition. Writes /content/degrade/result.json.
"""
import os, sys, json, subprocess, traceback
sys.path.insert(0, "/content")
import numpy as np
from pathlib import Path

WORK = Path("/content/degrade"); WORK.mkdir(parents=True, exist_ok=True)
RES = WORK / "result.json"; ST = {"stage": "start", "EER": {}}
def save(): RES.write_text(json.dumps(ST, default=str))
def log(m): ST["stage"] = m; save(); print(m, flush=True)
save()
DF_ARENA_REPO = "Speech-Arena-2025/DF_Arena_1B_V_1"
SR = 16000; SEG = 64600; N = int(os.environ.get("N", "70"))


def eer(real, fake):
    from sklearn.metrics import roc_curve
    if not len(real) or not len(fake): return float("nan")
    s = np.r_[real, fake]; y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    fpr, tpr, _ = roc_curve(y, s); fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr))); return float((fpr[i]+fnr[i])/2)


def segs(w):
    if len(w) <= SEG: return [np.tile(w, SEG//max(1,len(w))+1)[:SEG].astype("float32")]
    return [w[s:s+SEG].astype("float32") for s in range(0, len(w)-SEG+1, 48000)] or [w[:SEG].astype("float32")]


# ---- degradations (each: float32 16k -> float32 16k) ----
def deg_clean(w): return w

def deg_narrowband(w):
    import librosa
    return librosa.resample(librosa.resample(w, orig_sr=SR, target_sr=8000), orig_sr=8000, target_sr=SR).astype("float32")

def deg_mulaw(w):
    import torch, torchaudio
    x = torch.from_numpy(w).clamp(-1, 1)
    enc = torchaudio.functional.mu_law_encoding(x, 256)
    return torchaudio.functional.mu_law_decoding(enc, 256).numpy().astype("float32")

def deg_noise(w, snr_db=10.0):
    p = np.mean(w**2) + 1e-12
    n = np.random.randn(len(w)).astype("float32")
    n *= np.sqrt(p / (10**(snr_db/10)) / (np.mean(n**2)+1e-12))
    return (w + n).astype("float32")

def deg_mp3(w, kbps=24):
    import soundfile as sf
    wav = WORK/"t.wav"; mp3 = WORK/"t.mp3"
    sf.write(str(wav), w, SR)
    subprocess.run(["ffmpeg","-y","-i",str(wav),"-b:a",f"{kbps}k",str(mp3)], capture_output=True)
    subprocess.run(["ffmpeg","-y","-i",str(mp3),"-ar","16000",str(WORK/"t2.wav")], capture_output=True)
    import librosa
    out,_ = librosa.load(str(WORK/"t2.wav"), sr=SR, mono=True); return out.astype("float32")

def deg_phone(w):
    # narrowband + mu-law + mild noise = telephony-ish
    return deg_noise(deg_mulaw(deg_narrowband(w)), 15.0)


def main():
    import torch, librosa
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device {DEV}")

    log("loading real + transcripts")
    reals, texts = [], []
    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    for ex in ds:
        a = ex["audio"]; w = np.asarray(a["array"], dtype=np.float32)
        if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
        t = (ex.get("text") or "").strip()
        if len(w) >= SR*1.5 and t:
            reals.append(w[:SR*6]); texts.append(t.capitalize() if t.isupper() else t)
        if len(reals) >= N: break
    log(f"real {len(reals)}")

    log("generating VITS fakes")
    from src.data.tts_gen import VitsTTS
    v = VitsTTS("en", DEV); fakes = []
    for t in texts:
        try: fakes.append(v(t)[:SR*6])
        except Exception: pass
    del v; torch.cuda.empty_cache()
    log(f"fake {len(fakes)}")

    log("load DF-Arena")
    dfa_dir = snapshot_download(DF_ARENA_REPO)
    from transformers import AutoModel
    cwd = os.getcwd(); os.chdir(dfa_dir)
    try:
        dfa = AutoModel.from_pretrained(dfa_dir, trust_remote_code=True, local_files_only=True,
                                        low_cpu_mem_usage=True).eval().to(DEV)
    finally:
        os.chdir(cwd)
    fk = int(dfa.config.label2id["spoof"])

    def score(w):
        ss = []
        for s in segs(w):
            x = torch.from_numpy(np.ascontiguousarray(s)).to(DEV)
            with torch.inference_mode(): lg = dfa(input_values=x)["logits"]
            ss.append(float(torch.softmax(lg.float(), -1)[0, fk]))
        return max(ss)

    conditions = {"clean": deg_clean, "narrowband8k": deg_narrowband, "mulaw": deg_mulaw,
                  "mp3_24k": deg_mp3, "noise_snr10": deg_noise, "phone": deg_phone}
    for cname, fn in conditions.items():
        log(f"scoring [{cname}]")
        try:
            rs = [score(fn(w)) for w in reals]
            fs = [score(fn(w)) for w in fakes]
            ST["EER"][cname] = round(eer(rs, fs), 4)
            ST.setdefault("means", {})[cname] = [round(float(np.mean(rs)),3), round(float(np.mean(fs)),3)]
            save(); log(f"[{cname}] EER={ST['EER'][cname]} (real {ST['means'][cname][0]} / fake {ST['means'][cname][1]})")
        except Exception as e:
            ST["EER"][cname] = f"ERR {str(e)[:80]}"; save()
    ST["stage"] = "DONE"; save(); log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        ST["stage"] = "ERROR"; ST["err"] = str(e)[:300]; ST["tb"] = traceback.format_exc()[-1800:]; save(); raise
