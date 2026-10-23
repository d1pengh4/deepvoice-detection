"""Leak-free Korean/degradation fine-tuning and hard-gate evaluation.

This supersedes colab_finetune_v2_korean.py, whose Korean validation examples were
also present in training.  The split here happens before synthesis/augmentation.
It reports Korean bonafide false-positive rates and condition-specific EERs and
only marks a checkpoint eligible when the Korean-real gate is satisfied.
"""
import json, os, random, sys, traceback
from pathlib import Path

sys.path.insert(0, "/content")
import librosa
import numpy as np
import torch
import torch.nn as nn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SR, SEG = 16000, 64600
N_TRAIN = int(os.environ.get("N_TRAIN", "5000"))
N_VAL = int(os.environ.get("N_VAL", "1200"))
N_KO = int(os.environ.get("N_KO", "1000"))
EPOCHS = int(os.environ.get("EPOCHS", "5"))
BATCH = int(os.environ.get("BATCH", "8"))
ACCUM = int(os.environ.get("ACCUM", "2"))
LR = float(os.environ.get("LR", "8e-6"))
HEAD_LR = float(os.environ.get("HEAD_LR", "8e-5"))
WORK = Path("/content/hardgate")
WORK.mkdir(parents=True, exist_ok=True)
RES = WORK / "result.json"
ST = {"stage": "start", "epochs": [], "leak_free": True}


def save():
    RES.write_text(json.dumps(ST, default=str))


def log(message):
    ST["stage"] = message
    save()
    print(message, flush=True)


def fit(wav, n=SEG):
    wav = np.asarray(wav, dtype=np.float32)
    if not len(wav):
        return np.zeros(n, np.float32)
    return wav[:n] if len(wav) >= n else np.tile(wav, n // len(wav) + 1)[:n]


def eer_and_threshold(real, fake):
    from sklearn.metrics import roc_curve
    scores = np.r_[real, fake]
    labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thresholds[i])


def load_asv(split, n):
    from datasets import load_dataset
    ds = load_dataset("Bisher/ASVspoof_2019_LA", split=split, streaming=True)
    real, fake = [], []
    half = n // 2
    for ex in ds:
        audio, key = ex.get("audio"), ex.get("key")
        if audio is None or key is None:
            continue
        target = real if int(key) == 0 else fake
        if len(target) >= half:
            continue
        wav = np.asarray(audio["array"], np.float32)
        if wav.ndim > 1:
            wav = wav.mean(-1)
        if audio["sampling_rate"] != SR:
            wav = librosa.resample(wav, orig_sr=audio["sampling_rate"], target_sr=SR)
        if len(wav) >= SR:
            target.append(wav[: SR * 5])
        if len(real) >= half and len(fake) >= half:
            break
    return real, fake


def load_korean(n):
    """Return disjoint train/validation originals and transcripts."""
    from datasets import load_dataset
    rows = []
    ds = load_dataset("Bingsu/zeroth-korean", split="train", streaming=True)
    for ex in ds:
        audio = ex.get("audio")
        text = (ex.get("text") or "").strip()
        if audio is None or not text:
            continue
        wav = np.asarray(audio["array"], np.float32)
        if wav.ndim > 1:
            wav = wav.mean(-1)
        if audio["sampling_rate"] != SR:
            wav = librosa.resample(wav, orig_sr=audio["sampling_rate"], target_sr=SR)
        if len(wav) >= SR * 1.2:
            rows.append((wav[: SR * 5], text))
        if len(rows) >= n:
            break
    # Streaming order can group speakers; use a deterministic shuffled split.
    random.Random(236749).shuffle(rows)
    n_val = max(100, len(rows) // 5)
    return rows[n_val:], rows[:n_val]


def synth_vits(rows, split_name):
    from src.data.tts_gen import VitsTTS
    gen = VitsTTS("ko", DEV)
    output = []
    for index, (_, text) in enumerate(rows, 1):
        wav = gen(text)
        # Never turn failed/zero synthesis into an easy fake shortcut.
        if len(wav) >= SR and float(np.sqrt(np.mean(wav ** 2))) > 1e-4:
            output.append(wav[: SR * 5])
        if index % 100 == 0:
            ST[f"{split_name}_synth_progress"] = f"{index}/{len(rows)} valid={len(output)}"
            save()
    del gen
    torch.cuda.empty_cache()
    return output


def d_noise(wav, snr=10.0):
    power = np.mean(wav ** 2) + 1e-12
    noise = np.random.default_rng(236749).standard_normal(len(wav)).astype(np.float32)
    noise *= np.sqrt(power / (10 ** (snr / 10)) / (np.mean(noise ** 2) + 1e-12))
    return (wav + noise).astype(np.float32)


def d_phone(wav):
    from src.augment import TelephonyCodec
    codec = TelephonyCodec(p=1.0)
    # Thousands of per-sample ffmpeg encode/decode subprocesses dominate runtime.
    # Use the built-in narrowband + mu-law DSP path for training/gating; a small
    # shortlisted checkpoint is rechecked with real ffmpeg codecs afterward.
    codec._ffmpeg = False
    return d_noise(codec(wav, SR), 15.0)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        from src.model import AASISTLite, SSLFrontend
        self.frontend = SSLFrontend("facebook/wav2vec2-xls-r-300m", freeze=False)
        self.backend = AASISTLite(self.frontend.hidden, dim=256)
        self.head = nn.Linear(256, 1)

    def forward(self, wav):
        return self.head(self.backend(self.frontend(wav))).squeeze(1)


def main():
    from src.augment import default_cascade

    log("load ASVspoof")
    asv_tr_real, asv_tr_fake = load_asv("train", N_TRAIN)
    asv_va_real, asv_va_fake = load_asv("validation", N_VAL)
    log("load disjoint Korean originals")
    ko_train_rows, ko_val_rows = load_korean(N_KO)
    log(f"Korean split train={len(ko_train_rows)} val={len(ko_val_rows)}")
    log("synth disjoint Korean VITS")
    ko_train_fake = synth_vits(ko_train_rows, "ko_train")
    ko_val_fake = synth_vits(ko_val_rows, "ko_val")

    ko_train_real = [w for w, _ in ko_train_rows]
    ko_val_real = [w for w, _ in ko_val_rows]
    train = ([(w, 0) for w in asv_tr_real + ko_train_real]
             + [(w, 1) for w in asv_tr_fake + ko_train_fake])
    random.Random(236749).shuffle(train)
    ST["counts"] = {"train": len(train), "ko_train_real": len(ko_train_real),
                    "ko_train_fake": len(ko_train_fake), "ko_val_real": len(ko_val_real),
                    "ko_val_fake": len(ko_val_fake)}
    save()

    conditions = {"clean": lambda x: x, "noise": d_noise, "phone": d_phone}
    # ASV validation estimates generic discrimination. Korean validation is fully held out.
    log("build fixed leak-free validation degradations")
    val_sets = {}
    for condition, fn in conditions.items():
        val_sets[f"asv_{condition}"] = ([fit(fn(w)) for w in asv_va_real],
                                         [fit(fn(w)) for w in asv_va_fake])
        val_sets[f"ko_{condition}"] = ([fit(fn(w)) for w in ko_val_real],
                                        [fit(fn(w)) for w in ko_val_fake])

    model = Detector().to(DEV)
    backbone = list(model.frontend.ssl.parameters())
    backbone_ids = {id(p) for p in backbone}
    heads = [p for p in model.parameters() if id(p) not in backbone_ids]
    opt = torch.optim.AdamW([{"params": backbone, "lr": LR},
                             {"params": heads, "lr": HEAD_LR}], weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    cascade = default_cascade(SR)
    for op in cascade.ops:
        if hasattr(op, "_ffmpeg"):
            op._ffmpeg = False

    @torch.no_grad()
    def predict(wavs):
        model.eval()
        chunks = []
        for i in range(0, len(wavs), BATCH):
            batch = torch.from_numpy(np.stack(wavs[i:i + BATCH])).to(DEV)
            chunks.append(torch.sigmoid(model(batch)).float().cpu().numpy())
        return np.concatenate(chunks) if chunks else np.array([])

    def evaluate():
        result = {}
        for name, (real_wavs, fake_wavs) in val_sets.items():
            real_scores, fake_scores = predict(real_wavs), predict(fake_wavs)
            value, threshold = eer_and_threshold(real_scores, fake_scores)
            result[name] = round(value, 4)
            result[name + "_threshold"] = round(threshold, 4)
            result[name + "_real_fp@0.5"] = round(float(np.mean(real_scores >= 0.5)), 4)
            result[name + "_real_p95"] = round(float(np.quantile(real_scores, 0.95)), 4)
        result["eligible"] = bool(
            result["ko_clean_real_fp@0.5"] < 0.03
            and result["ko_noise_real_fp@0.5"] < 0.05
            and result["ko_phone_real_fp@0.5"] < 0.05
            and result["ko_clean"] < 0.10
            and result["ko_noise"] < 0.15
            and result["ko_phone"] < 0.15
        )
        return result

    log(f"train={len(train)} fine-tuning")
    best_gate = None
    for epoch in range(EPOCHS):
        model.train()
        random.Random(236749 + epoch).shuffle(train)
        opt.zero_grad()
        total = batches = 0
        for start in range(0, len(train), BATCH):
            items = train[start:start + BATCH]
            audio = np.stack([fit(cascade(w, SR)) for w, _ in items]).astype(np.float32)
            labels = torch.tensor([y for _, y in items], dtype=torch.float32, device=DEV)
            loss = loss_fn(model(torch.from_numpy(audio).to(DEV)), labels) / ACCUM
            loss.backward()
            total += float(loss) * ACCUM
            batches += 1
            if batches % ACCUM == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
                opt.zero_grad()
            if batches % 100 == 0:
                ST["progress"] = f"ep{epoch} {start}/{len(train)} loss={total/batches:.4f}"
                save()
        metrics = evaluate()
        metrics.update(epoch=epoch, loss=round(total / max(1, batches), 4))
        ST["epochs"].append(metrics)
        save()
        log(f"ep{epoch} {metrics}")
        if metrics["eligible"]:
            best_gate = metrics
            state = {k: (v.half() if v.is_floating_point() else v)
                     for k, v in model.state_dict().items()}
            torch.save({"model": state, "arch": "xlsr_aasist_bce_hardgate_v3",
                        "fp16": True, "gate": metrics}, WORK / "eligible.pt")

    ST["final"] = ST["epochs"][-1]
    ST["best_eligible"] = best_gate
    ST["stage"] = "DONE_ELIGIBLE" if best_gate else "DONE_REJECTED"
    save()
    log(ST["stage"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        ST.update(stage="ERROR", err=str(exc)[:500], tb=traceback.format_exc()[-3000:])
        save()
        raise
