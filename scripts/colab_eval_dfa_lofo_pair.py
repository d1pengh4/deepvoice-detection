"""Paired DF-Arena/LOFO scores on two generator-family holdouts.

Kokoro is used to choose a fusion rule and Speechify is the untouched confirmation
family.  All raw paired arrays are persisted so local analysis cannot silently
retune on the confirmation set.
"""
import io
import json
import os
import sys
import traceback
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if Path("/content/src").is_dir():
    sys.path.insert(0, "/content")

from scripts.colab_finetune_v3_hardgate import d_noise, d_phone, fit
from scripts.colab_finetune_v4_lofo import Detector, family, source_id

SR = 16000
SEG = 64600
BATCH = 8
WORK = Path(os.environ.get("PAIR_WORK", "/content/dfa_lofo_pair"))
WORK.mkdir(parents=True, exist_ok=True)
RES = WORK / "result.json"
STATE = {"stage": "start", "families": {}}


def save():
    tmp = RES.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATE, default=str))
    tmp.replace(RES)


def log(message):
    STATE["stage"] = message
    save()
    print(message, flush=True)


def decode(audio):
    source = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else audio["path"]
    wav, rate = sf.read(source, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(-1)
    if rate != SR:
        wav = librosa.resample(wav, orig_sr=rate, target_sr=SR)
    return wav[:SR * 5]


def eer(real, fake):
    from sklearn.metrics import roc_curve
    labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    scores = np.r_[real, fake]
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2)


@torch.no_grad()
def lofo_scores(model, wavs):
    out = []
    for start in range(0, len(wavs), BATCH):
        batch = np.stack([fit(w) for w in wavs[start:start + BATCH]])
        out.extend(torch.sigmoid(model(torch.from_numpy(batch).cuda())).float().cpu().numpy())
    return np.asarray(out)


def dfa_segments(wav):
    wav = np.asarray(wav, np.float32)
    if len(wav) <= SEG:
        return [fit(wav)]
    starts = list(range(0, len(wav) - SEG + 1, SEG))
    if starts[-1] != len(wav) - SEG:
        starts.append(len(wav) - SEG)
    return [wav[s:s + SEG] for s in starts]


@torch.no_grad()
def dfa_scores(model, fake_index, wavs):
    output = []
    input_dtype = next(model.parameters()).dtype
    for wav in wavs:
        values = []
        for segment in dfa_segments(wav):
            inputs = torch.from_numpy(segment).to(device="cuda", dtype=input_dtype)
            logits = model(input_values=inputs)["logits"]
            values.append(float(torch.softmax(logits.float(), -1)[0, fake_index]))
        output.append(max(values))
    return np.asarray(output)


def load_eval_audio():
    from datasets import Audio, load_dataset
    ds = load_dataset("garystafford/deepfake-audio-detection", split="train")
    ds = ds.cast_column("audio", Audio(decode=False))
    real_groups, fake_groups = {}, {}
    for i, ex in enumerate(ds):
        path = ex["audio"].get("path") or ""
        if int(ex["label"]) == 0:
            real_groups.setdefault(source_id(path), []).append(i)
        else:
            fake_groups.setdefault(family(path), []).append(i)
    groups = sorted(real_groups)
    import random
    random.Random(236749).shuffle(groups)
    n_hold = max(1, len(groups) // 7)
    val_groups = set(groups[:n_hold])
    real_ids = [i for group, ids in real_groups.items() if group in val_groups for i in ids]
    # Match the original source-disjoint run's EXT_REAL_VAL=200 spacing.
    if len(real_ids) > 200:
        real_ids = [real_ids[i] for i in np.linspace(0, len(real_ids) - 1, 200, dtype=int)]
    real = [decode(ds[i]["audio"]) for i in real_ids]
    fakes = {fam: [decode(ds[i]["audio"]) for i in ids]
             for fam, ids in fake_groups.items() if fam in ("kokoro", "speechify")}
    return real, fakes


def main():
    log("load paired external audio")
    real, fakes = load_eval_audio()
    transforms = {"clean": lambda x: x, "noise": d_noise, "phone": d_phone}

    log("load DF-Arena")
    from huggingface_hub import snapshot_download
    from transformers import AutoModel
    dfa_dir = snapshot_download("Speech-Arena-2025/DF_Arena_1B_V_1")
    cwd = os.getcwd()
    os.chdir(dfa_dir)
    try:
        dfa = AutoModel.from_pretrained(
            dfa_dir, trust_remote_code=True, local_files_only=True,
            low_cpu_mem_usage=True).eval().cuda()
    finally:
        os.chdir(cwd)
    fake_index = int(dfa.config.label2id["spoof"])

    checkpoints = {
        "kokoro": os.environ.get("KOKORO_CKPT", "/content/kokoro_epoch_0.pt"),
        "speechify": os.environ.get("SPEECHIFY_CKPT", "/content/hardgate_v4_lofo/epoch_0.pt"),
    }
    arrays = {}
    for fam in ("kokoro", "speechify"):
        checkpoint = Path(checkpoints[fam])
        model = None
        if checkpoint.exists():
            log(f"load LOFO {fam}")
            model = Detector().cuda()
            payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
            model.load_state_dict(payload["model"], strict=True)
            model.float().eval().cuda()
        else:
            log(f"LOFO checkpoint absent for {fam}; save paired DF-Arena only")
        fam_result = {}
        for condition, transform in transforms.items():
            log(f"score {fam} {condition}")
            r_wav = [fit(transform(w)) for w in real]
            f_wav = [fit(transform(w)) for w in fakes[fam]]
            dr, df = dfa_scores(dfa, fake_index, r_wav), dfa_scores(dfa, fake_index, f_wav)
            values = [("dfa_real", dr), ("dfa_fake", df)]
            if model is not None:
                lr, lf = lofo_scores(model, r_wav), lofo_scores(model, f_wav)
                values.extend((("lofo_real", lr), ("lofo_fake", lf)))
                fam_result[condition] = {
                    "lofo_eer": eer(lr, lf), "dfa_eer": eer(dr, df),
                    "n_real": len(lr), "n_fake": len(lf)}
            else:
                fam_result[condition] = {
                    "dfa_eer": eer(dr, df), "n_real": len(dr), "n_fake": len(df)}
            for prefix, value in values:
                arrays[f"{fam}_{condition}_{prefix}"] = value
            STATE["families"][fam] = fam_result
            save()
        if model is not None:
            del model
        torch.cuda.empty_cache()
    np.savez_compressed(WORK / "paired_scores.npz", **arrays)
    STATE["stage"] = "DONE"
    save()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        STATE.update(stage="ERROR", error=str(exc)[:500],
                     traceback=traceback.format_exc()[-3000:])
        save()
        raise
