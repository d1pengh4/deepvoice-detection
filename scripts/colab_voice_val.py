"""Colab CPU voice-detector validation harness (Dacon 236749).

Goal: turn "does a 2nd voice detector help?" from a submission gamble into a measurement.
Runs DF-Arena-1B (the baseline's voice spoof model) and a heterogeneous 2nd detector
(mo-thecreator/Deepfake-audio-detection, wav2vec2) over a labelled real/fake voice set,
then reports per-detector and *ensemble* EER. If the ensemble EER < DF-Arena-alone EER,
ensembling the voice axis is a validated upgrade for FILE(50%)+VOICE(20%) — the 70% of ADS
we have so far left untouched.

Writes /content/voice_val_result.json (polled/downloaded by the driver). CPU-only.
Run with: HF_TOKEN=... nohup python -u colab_voice_val.py > vv.log 2>&1 &
"""
import os, sys, json, time, glob, random, traceback
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

RESULT = "/content/voice_val_result.json"
STATE = {"stage": "start", "t0": time.time()}
DF_ARENA_REPO = "Speech-Arena-2025/DF_Arena_1B_V_1"
DET2_REPO = "mo-thecreator/Deepfake-audio-detection"
VOICE_DS = "garystafford/deepfake-audio-detection"
N_PER_CLASS = 100           # GPU is fast — use a solid sample
ONE_SEG = False             # score all 4 s segments per clip (baseline behaviour)
SR = 16000
SEG = 64600


def save(**kw):
    STATE.update(kw); STATE["elapsed"] = round(time.time() - STATE["t0"], 1)
    with open(RESULT, "w") as f:
        json.dump(STATE, f, indent=2)


def eer(scores, labels):
    import numpy as np
    from sklearn.metrics import roc_curve
    labels = np.asarray(labels); scores = np.asarray(scores)
    if len(labels) < 2 or labels.min() == labels.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2)


def list_audio(root):
    exts = (".wav", ".flac", ".mp3", ".m4a", ".ogg")
    out = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.lower().endswith(exts):
                out.append(os.path.join(dp, fn))
    return out


def load_wav(path):
    import librosa, numpy as np
    w, _ = librosa.load(path, sr=SR, mono=True, dtype="float32")
    return w


def segs(w):
    import numpy as np
    if len(w) <= SEG:
        r = SEG // max(1, len(w)) + 1
        return [np.tile(w, r)[:SEG].astype("float32")]
    return [w[s:s+SEG].astype("float32") for s in range(0, len(w)-SEG+1, 48000)] or [w[:SEG]]


def main():
    import numpy as np
    from huggingface_hub import snapshot_download
    import torch
    torch.set_num_threads(os.cpu_count() or 4)
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    save(stage="start", device=DEV)

    save(stage="download_data")
    ds_dir = snapshot_download(VOICE_DS, repo_type="dataset")
    # garystafford layout: real/ and fake/ dirs (audio files)
    real_root = os.path.join(ds_dir, "real"); fake_root = os.path.join(ds_dir, "fake")
    reals = list_audio(real_root if os.path.isdir(real_root) else ds_dir)
    fakes = list_audio(fake_root if os.path.isdir(fake_root) else ds_dir)
    random.seed(0); random.shuffle(reals); random.shuffle(fakes)
    reals, fakes = reals[:N_PER_CLASS], fakes[:N_PER_CLASS]
    save(stage="data_ready", n_real=len(reals), n_fake=len(fakes))
    if not reals or not fakes:
        save(stage="ERROR", err="no real/fake audio found", dirs=os.listdir(ds_dir)); return
    files = reals + fakes
    labels = [0]*len(reals) + [1]*len(fakes)      # 1 = fake/spoof
    wavs = [load_wav(f) for f in files]

    # ---- DF-Arena-1B ----
    save(stage="download_df_arena")
    dfa_dir = snapshot_download(DF_ARENA_REPO)
    save(stage="load_df_arena")
    # DF-Arena ships custom modeling with RELATIVE imports (from .backbone / .conformer),
    # so it must load as a package. HF's trust_remote_code path copies the modules into a
    # proper package and resolves the relative imports — use AutoModel with the config's
    # auto_map (AutoModel -> modeling_antispoofing.DF_Arena_1B_Antispoofing).
    from transformers import AutoModel
    cwd = os.getcwd(); os.chdir(dfa_dir)
    try:
        dfa = AutoModel.from_pretrained(
            dfa_dir, trust_remote_code=True, local_files_only=True, low_cpu_mem_usage=True
        ).eval().to(DEV)
    finally:
        os.chdir(cwd)
    fake_idx = int(dfa.config.label2id["spoof"])   # spoof=0 for DF-Arena
    save(stage="score_df_arena", fake_idx=fake_idx)
    dfa_scores = []
    for i, w in enumerate(wavs):
        ss = []
        seg_list = segs(w)[:1] if ONE_SEG else segs(w)
        for s in seg_list:
            x = torch.from_numpy(s).to(DEV)  # 1D [64600], as the baseline feeds it
            with torch.inference_mode():
                logit = dfa(input_values=x)["logits"]
            p = torch.softmax(logit.float(), dim=-1)[0, fake_idx]
            ss.append(float(p))
        dfa_scores.append(max(ss))
        if i % 10 == 0:
            save(stage="score_df_arena", prog=f"{i}/{len(wavs)}", partial_eer=eer(dfa_scores, labels[:len(dfa_scores)]))
    dfa_eer = eer(dfa_scores, labels)
    save(stage="df_arena_done", DF_ARENA_VOICE_EER=round(dfa_eer, 4))

    # ---- 2nd detector (wav2vec2 classifier) ----
    save(stage="load_det2")
    from transformers import AutoModelForAudioClassification, AutoFeatureExtractor
    d2 = AutoModelForAudioClassification.from_pretrained(DET2_REPO).eval().to(DEV)
    fe = AutoFeatureExtractor.from_pretrained(DET2_REPO)
    id2 = {i: l.lower() for i, l in d2.config.id2label.items()}
    # find the "fake/spoof" index
    d2_fake = next((i for i, l in id2.items() if any(k in l for k in ("fake", "spoof"))), 0)
    save(stage="score_det2", det2_labels=id2, det2_fake_idx=d2_fake)
    d2_scores = []
    for i, w in enumerate(wavs):
        inp = {k: v.to(DEV) for k, v in fe(w, sampling_rate=SR, return_tensors="pt").items()}
        with torch.inference_mode():
            logit = d2(**inp).logits
        p = torch.softmax(logit.float(), dim=-1)[0, d2_fake]
        d2_scores.append(float(p))
        if i % 40 == 0:
            save(stage="score_det2", prog=f"{i}/{len(wavs)}")
    d2_eer = eer(d2_scores, labels)

    # ---- ensembles (rank-averaged, scale-free) ----
    def rank(x):
        x = np.asarray(x); order = x.argsort().argsort().astype("float64")
        return order / max(1, len(x) - 1)
    r1, r2 = rank(dfa_scores), rank(d2_scores)
    ens_scores = {f"w{w:.1f}": (1-w)*r1 + w*r2 for w in (0.2, 0.3, 0.4, 0.5)}
    ens_eer = {k: round(eer(v, labels), 4) for k, v in ens_scores.items()}
    best_w = min(ens_eer, key=ens_eer.get)

    save(stage="DONE",
         DF_ARENA_VOICE_EER=round(dfa_eer, 4),
         DET2_VOICE_EER=round(d2_eer, 4),
         ENSEMBLE_EER=ens_eer,
         BEST_ENSEMBLE=f"{best_w} -> {ens_eer[best_w]}",
         ENSEMBLE_HELPS=bool(ens_eer[best_w] < dfa_eer - 0.005),
         verdict=("ensemble improves VOICE" if ens_eer[best_w] < dfa_eer - 0.005
                  else "no reliable gain — keep DF-Arena alone"))


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        save(stage="ERROR", err=str(e)[:300], tb=traceback.format_exc()[-1500:])
        raise
