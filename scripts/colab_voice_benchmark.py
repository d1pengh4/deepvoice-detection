"""Hard voice benchmark + DF-Arena per-generator diagnosis (L4).

The competition tests UNSEEN generators; garystafford was too easy (DF-Arena EER 0.04).
Here we synthesize a HARD, real-test-like voice set — real fleurs speech vs diverse modern
TTS families (VITS-ko, VITS-en, SpeechT5, Bark) built from the SAME transcripts — and
measure DF-Arena's EER **per generator family**. This finally shows WHERE DF-Arena is weak
(the 0.8 headroom) instead of guessing, and gives a hard val set to test any complement on.

Also optionally scores a 2nd detector for ensemble complementarity.
Writes /content/vbench/result.json.
"""
import os, sys, json, time, traceback
sys.path.insert(0, "/content")
import numpy as np
from pathlib import Path

WORK = Path("/content/vbench"); WORK.mkdir(parents=True, exist_ok=True)
RES = WORK / "result.json"; ST = {"stage": "start"}
def save(): RES.write_text(json.dumps(ST, default=str))
def log(m): ST["stage"] = m; save(); print(m, flush=True)
save()

DF_ARENA_REPO = "Speech-Arena-2025/DF_Arena_1B_V_1"
SR = 16000; SEG = 64600
N_REAL = int(os.environ.get("N_REAL", "120"))
N_PER_TTS = int(os.environ.get("N_PER_TTS", "60"))
DET2 = os.environ.get("DET2", "").strip() or None    # optional 2nd HF audio-classification detector


def eer(real_scores, fake_scores):
    from sklearn.metrics import roc_curve
    if len(real_scores) < 1 or len(fake_scores) < 1:
        return float("nan")
    s = np.r_[real_scores, fake_scores]; y = np.r_[np.zeros(len(real_scores)), np.ones(len(fake_scores))]
    fpr, tpr, _ = roc_curve(y, s); fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def segs(w):
    if len(w) <= SEG:
        return [np.tile(w, SEG // max(1, len(w)) + 1)[:SEG].astype("float32")]
    return [w[s:s+SEG].astype("float32") for s in range(0, len(w)-SEG+1, 48000)] or [w[:SEG].astype("float32")]


def main():
    import torch, librosa
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device {DEV}")

    # ---- real speech + TRANSCRIPTS (librispeech has text → content-matched TTS,
    #      removing the domain confound the first benchmark had) ----
    log("loading real speech + transcripts (librispeech)")
    reals, real_texts = [], []
    ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
    for ex in ds:
        a = ex["audio"]; w = np.asarray(a["array"], dtype=np.float32)
        if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
        t = (ex.get("text") or "").strip()
        if len(w) >= SR*1.5 and t:
            reals.append(w[:SR*6]); real_texts.append(t.capitalize() if t.isupper() else t)
    reals, real_texts = reals[:N_REAL], real_texts[:N_REAL]
    log(f"real {len(reals)} (with transcripts)")

    # ---- CONTENT-MATCHED TTS fakes: synth the SAME transcripts → fair deepfake test ----
    from src.data.tts_gen import VitsTTS, SpeechT5TTS, BarkTTS, synth
    en_texts = (real_texts * (N_PER_TTS // max(1, len(real_texts)) + 1))[:N_PER_TTS]
    fam_wavs = {}   # family -> list of wav

    def run_family(name, ctor, tx):
        try:
            log(f"TTS {name}")
            g = ctor(); pairs = synth(g, tx, N_PER_TTS)
            del g; torch.cuda.empty_cache()
            fam_wavs[name] = [w for _, w in pairs]
            log(f"{name} -> {len(fam_wavs[name])}")
        except Exception as e:
            ST[f"{name}_err"] = str(e)[:150]; save(); log(f"{name} failed: {str(e)[:80]}")
            torch.cuda.empty_cache()

    run_family("vits_en", lambda: VitsTTS("en", DEV), en_texts)
    run_family("speecht5", lambda: SpeechT5TTS(DEV), en_texts)
    run_family("bark", lambda: BarkTTS(DEV), en_texts)

    # ---- DF-Arena scoring ----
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

    def dfa_score(w):
        ss = []
        for s in segs(w):
            x = torch.from_numpy(s).to(DEV)
            with torch.inference_mode():
                lg = dfa(input_values=x)["logits"]
            ss.append(float(torch.softmax(lg.float(), -1)[0, fk]))
        return max(ss)

    log("scoring DF-Arena on real")
    real_dfa = [dfa_score(w) for w in reals]
    dfa_by_fam = {}
    for fam, ws in fam_wavs.items():
        if ws:
            log(f"scoring DF-Arena on {fam}")
            fs = [dfa_score(w) for w in ws]
            dfa_by_fam[fam] = fs
            ST.setdefault("DF_ARENA_EER", {})[fam] = round(eer(real_dfa, fs), 4)
            save()

    # ---- optional 2nd detector ----
    det2_by_fam = {}
    if DET2:
        try:
            log(f"load det2 {DET2}")
            from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
            d2 = AutoModelForAudioClassification.from_pretrained(DET2).eval().to(DEV)
            fe = AutoFeatureExtractor.from_pretrained(DET2)
            id2 = {i: l.lower() for i, l in d2.config.id2label.items()}
            d2f = next((i for i, l in id2.items() if any(k in l for k in ("fake", "spoof"))), 0)

            def d2_score(w):
                inp = {k: v.to(DEV) for k, v in fe(w, sampling_rate=SR, return_tensors="pt").items()}
                with torch.inference_mode():
                    lg = d2(**inp).logits
                return float(torch.softmax(lg.float(), -1)[0, d2f])
            real_d2 = [d2_score(w) for w in reals]
            for fam, ws in fam_wavs.items():
                if ws:
                    fs = [d2_score(w) for w in ws]; det2_by_fam[fam] = fs
                    ST.setdefault("DET2_EER", {})[fam] = round(eer(real_d2, fs), 4)
                    # ensemble (rank-avg) EER
                    def rank(x):
                        x = np.asarray(x); return x.argsort().argsort() / max(1, len(x)-1)
                    allr = rank(real_dfa + real_d2[:0])  # placeholder
                    save()
        except Exception as e:
            ST["det2_err"] = str(e)[:150]; save()

    # overall DF-Arena EER (real vs all fakes)
    all_fake = [s for fs in dfa_by_fam.values() for s in fs]
    ST["DF_ARENA_EER_overall"] = round(eer(real_dfa, all_fake), 4)
    ST["stage"] = "DONE"; save()
    log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        ST["stage"] = "ERROR"; ST["err"] = str(e)[:300]; ST["tb"] = traceback.format_exc()[-1800:]; save(); raise
