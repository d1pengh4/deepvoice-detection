"""Decisive hard test: does DF-Arena have ANY weakness on SOTA voice cloning (XTTS-v2)?

DF-Arena perfectly detects open TTS (VITS/SpeechT5/Bark, EER 0.0 even content-matched).
XTTS-v2 is SOTA multilingual voice cloning — content+speaker-matched fakes, the most
realistic deepfake and the likeliest to be out of DF-Arena's training distribution. If
DF-Arena's EER on XTTS is meaningfully > 0, that is exploitable headroom toward 0.8. If it
is ~0 too, the "find DF-Arena's weakness with accessible generators" path is closed.

real = librispeech clips; fake = XTTS clone of each (its own transcript, its own voice as ref).
Writes /content/xtts/result.json.
"""
import os, sys, json, traceback
sys.path.insert(0, "/content")
import numpy as np
from pathlib import Path

WORK = Path("/content/xtts"); WORK.mkdir(parents=True, exist_ok=True)
REFDIR = WORK / "refs"; REFDIR.mkdir(exist_ok=True)
RES = WORK / "result.json"; ST = {"stage": "start"}
def save(): RES.write_text(json.dumps(ST, default=str))
def log(m): ST["stage"] = m; save(); print(m, flush=True)
save()

DF_ARENA_REPO = "Speech-Arena-2025/DF_Arena_1B_V_1"
SR = 16000; SEG = 64600
N = int(os.environ.get("N_XTTS", "50"))


def eer(real, fake):
    from sklearn.metrics import roc_curve
    if not len(real) or not len(fake): return float("nan")
    s = np.r_[real, fake]; y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    fpr, tpr, _ = roc_curve(y, s); fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr))); return float((fpr[i]+fnr[i])/2)


def segs(w):
    if len(w) <= SEG: return [np.tile(w, SEG//max(1,len(w))+1)[:SEG].astype("float32")]
    return [w[s:s+SEG].astype("float32") for s in range(0, len(w)-SEG+1, 48000)] or [w[:SEG].astype("float32")]


def main():
    import torch, librosa, soundfile as sf
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device {DEV}")

    # real speech + transcripts + save refs for cloning
    log("loading librispeech")
    reals, texts, refs = [], [], []
    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    for i, ex in enumerate(ds):
        a = ex["audio"]; w = np.asarray(a["array"], dtype=np.float32)
        if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
        t = (ex.get("text") or "").strip()
        if len(w) < SR*2 or not t: continue
        w = w[:SR*6]; rp = str(REFDIR/f"ref_{i:04d}.wav"); sf.write(rp, w, SR)
        reals.append(w); texts.append(t.capitalize() if t.isupper() else t); refs.append(rp)
        if len(reals) >= N: break
    log(f"real {len(reals)}")

    # XTTS clones
    log("loading XTTS-v2")
    from src.data.tts_gen import XttsClone
    xt = XttsClone(DEV)
    fakes = []
    log("cloning")
    for i, (t, r) in enumerate(zip(texts, refs)):
        try:
            fakes.append(xt.clone(t, r, "en"))
        except Exception as e:
            ST["clone_err"] = str(e)[:150]; save()
        if i % 10 == 0: log(f"cloning {i}/{len(texts)}")
    del xt; torch.cuda.empty_cache()
    log(f"xtts fakes {len(fakes)}")

    # DF-Arena scoring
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
            x = torch.from_numpy(s).to(DEV)
            with torch.inference_mode(): lg = dfa(input_values=x)["logits"]
            ss.append(float(torch.softmax(lg.float(), -1)[0, fk]))
        return max(ss)

    log("scoring")
    real_s = [score(w) for w in reals]
    fake_s = [score(w) for w in fakes]
    ST["DF_ARENA_EER_xtts"] = round(eer(real_s, fake_s), 4)
    ST["real_mean"] = round(float(np.mean(real_s)), 3); ST["fake_mean"] = round(float(np.mean(fake_s)), 3)
    ST["stage"] = "DONE"; save()
    log(f"DONE EER_xtts={ST['DF_ARENA_EER_xtts']}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        ST["stage"] = "ERROR"; ST["err"] = str(e)[:300]; ST["tb"] = traceback.format_exc()[-1800:]; save(); raise
