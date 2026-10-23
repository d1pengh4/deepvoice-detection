"""Multi-family fine-tuning with a fully held-out generator family.

V3 proved that a VITS-only Korean gate can be solved without learning a
generator-invariant boundary.  This run adds five external TTS families to
training while reserving one entire family (Kokoro by default) for selection.
External real recordings are split by source/video id before decoding.
"""
import io, json, os, random, sys, traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
if Path("/content/src").is_dir():
    sys.path.insert(0, "/content")

import librosa
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn

from scripts.colab_finetune_v3_hardgate import (
    ACCUM, BATCH, DEV, EPOCHS, HEAD_LR, LR, N_KO, N_TRAIN, N_VAL, SR,
    Detector, d_noise, d_phone, eer_and_threshold, fit, load_asv,
    load_korean, synth_vits,
)

HOLDOUT = os.environ.get("HOLDOUT_FAMILY", "kokoro")
EXT_PER_FAMILY = int(os.environ.get("EXT_PER_FAMILY", "100"))
EXT_REAL_TRAIN = int(os.environ.get("EXT_REAL_TRAIN", "500"))
EXT_REAL_CAL = int(os.environ.get("EXT_REAL_CAL", "150"))
EXT_REAL_VAL = int(os.environ.get("EXT_REAL_VAL", "200"))
EXT_REPEAT = int(os.environ.get("EXT_REPEAT", "3"))
WORK = Path(os.environ.get("LOFO_WORK", "/content/hardgate_v4_lofo"))
WORK.mkdir(parents=True, exist_ok=True)
RES = WORK / "result.json"
ST = {"stage": "start", "epochs": [], "leak_free": True,
      "holdout_family": HOLDOUT}


def save():
    tmp = RES.with_suffix(".tmp")
    tmp.write_text(json.dumps(ST, default=str))
    tmp.replace(RES)


def log(message):
    ST["stage"] = message
    save()
    print(message, flush=True)


def family(path):
    name = Path(path).name.lower()
    return {"el_": "elevenlabs", "hg_": "kokoro", "hu_": "hume",
            "lv_": "luvvoice", "po_": "polly",
            "sp_": "speechify"}.get(name[:3], "unknown")


def source_id(path):
    parts = Path(path).stem.lower().split("_")
    return "_".join(parts[:2])


def decode(audio):
    source = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else audio["path"]
    wav, rate = sf.read(source, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        wav = wav.mean(-1)
    if rate != SR:
        wav = librosa.resample(wav, orig_sr=rate, target_sr=SR)
    return wav[:SR * 5]


def spaced(indices, n):
    if len(indices) <= n:
        return indices
    return [indices[i] for i in np.linspace(0, len(indices) - 1, n, dtype=int)]


def load_external_lofo():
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

    group_names = sorted(real_groups)
    random.Random(236749).shuffle(group_names)
    n_hold = max(1, len(group_names) // 7)
    val_groups = set(group_names[:n_hold])
    cal_groups = set(group_names[n_hold:2*n_hold])
    tr_groups = set(group_names) - val_groups - cal_groups
    tr_real_idx = [i for g, ids in real_groups.items() if g in tr_groups for i in ids]
    ca_real_idx = [i for g, ids in real_groups.items() if g in cal_groups for i in ids]
    va_real_idx = [i for g, ids in real_groups.items() if g in val_groups for i in ids]
    tr_real_idx = spaced(tr_real_idx, EXT_REAL_TRAIN)
    ca_real_idx = spaced(ca_real_idx, EXT_REAL_CAL)
    va_real_idx = spaced(va_real_idx, EXT_REAL_VAL)

    tr_fake_idx, ca_fake_idx = [], []
    for fam, ids in sorted(fake_groups.items()):
        if fam != HOLDOUT:
            by_source = {}
            for i in ids:
                path = ds[i]["audio"].get("path") or ""
                by_source.setdefault(source_id(path), []).append(i)
            sources = sorted(by_source)
            random.Random(236749).shuffle(sources)
            n_cal = max(1, len(sources) // 5)
            cal_sources = set(sources[:n_cal])
            train_ids = [i for s, values in by_source.items()
                         if s not in cal_sources for i in values]
            cal_ids = [i for s, values in by_source.items()
                       if s in cal_sources for i in values]
            tr_fake_idx.extend((i, fam) for i in spaced(train_ids, EXT_PER_FAMILY))
            ca_fake_idx.extend((i, fam) for i in cal_ids)
    va_fake_idx = [(i, HOLDOUT) for i in fake_groups.get(HOLDOUT, [])]
    if not va_fake_idx:
        raise ValueError(f"unknown/empty holdout family: {HOLDOUT}")

    tr_real = [decode(ds[i]["audio"]) for i in tr_real_idx]
    ca_real = [decode(ds[i]["audio"]) for i in ca_real_idx]
    va_real = [decode(ds[i]["audio"]) for i in va_real_idx]
    tr_fake = [decode(ds[i]["audio"]) for i, _ in tr_fake_idx]
    ca_fake = [decode(ds[i]["audio"]) for i, _ in ca_fake_idx]
    va_fake = [decode(ds[i]["audio"]) for i, _ in va_fake_idx]
    counts = {"train_real": len(tr_real), "cal_real": len(ca_real),
              "val_real": len(va_real), "train_fake": len(tr_fake),
              "cal_fake": len(ca_fake), "val_fake": len(va_fake),
              "train_families": sorted(f for f in fake_groups if f != HOLDOUT),
              "real_train_groups": len(tr_groups),
              "real_cal_groups": len(cal_groups),
              "real_val_groups": len(val_groups)}
    return tr_real, tr_fake, ca_real, ca_fake, va_real, va_fake, counts


def main():
    from src.augment import default_cascade

    log("load ASVspoof")
    asv_tr_real, asv_tr_fake = load_asv("train", N_TRAIN)
    asv_va_real, asv_va_fake = load_asv("validation", N_VAL)
    log("load disjoint Korean originals")
    ko_train_rows, ko_val_rows = load_korean(N_KO)
    log("synth disjoint Korean VITS")
    ko_train_fake = synth_vits(ko_train_rows, "ko_train")
    ko_val_fake = synth_vits(ko_val_rows, "ko_val")
    ko_train_real = [w for w, _ in ko_train_rows]
    ko_val_real = [w for w, _ in ko_val_rows]
    min_train_fake = max(1, int(0.9 * len(ko_train_rows)))
    min_val_fake = max(1, int(0.9 * len(ko_val_rows)))
    if len(ko_train_fake) < min_train_fake or len(ko_val_fake) < min_val_fake:
        raise RuntimeError(
            "Korean synthesis yield below 90%; install uroman and inspect VITS "
            f"before training (train={len(ko_train_fake)}/{len(ko_train_rows)}, "
            f"val={len(ko_val_fake)}/{len(ko_val_rows)})")

    log(f"load external LOFO holdout={HOLDOUT}")
    (ext_tr_real, ext_tr_fake, ext_ca_real, ext_ca_fake,
     ext_va_real, ext_va_fake, ext_counts) = load_external_lofo()
    external_train = ([(w, 0) for w in ext_tr_real] + [(w, 1) for w in ext_tr_fake])
    train = ([(w, 0) for w in asv_tr_real + ko_train_real]
             + [(w, 1) for w in asv_tr_fake + ko_train_fake]
             + external_train * EXT_REPEAT)
    random.Random(236749).shuffle(train)
    ST["counts"] = {"train": len(train), "external_repeat": EXT_REPEAT,
                    "ko_train_real": len(ko_train_real),
                    "ko_train_fake": len(ko_train_fake),
                    "ko_val_real": len(ko_val_real),
                    "ko_val_fake": len(ko_val_fake), **ext_counts}
    save()

    conditions = {"clean": lambda x: x, "noise": d_noise, "phone": d_phone}
    log("build fixed validation degradations")
    val_sets = {}
    for condition, fn in conditions.items():
        val_sets[f"asv_{condition}"] = ([fit(fn(w)) for w in asv_va_real],
                                         [fit(fn(w)) for w in asv_va_fake])
        val_sets[f"ko_{condition}"] = ([fit(fn(w)) for w in ko_val_real],
                                        [fit(fn(w)) for w in ko_val_fake])
        val_sets[f"extcal_{condition}"] = ([fit(fn(w)) for w in ext_ca_real],
                                            [fit(fn(w)) for w in ext_ca_fake])
        val_sets[f"unseen_{condition}"] = ([fit(fn(w)) for w in ext_va_real],
                                            [fit(fn(w)) for w in ext_va_fake])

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
            batch = torch.from_numpy(np.stack(wavs[i:i+BATCH])).to(DEV)
            chunks.append(torch.sigmoid(model(batch)).float().cpu().numpy())
        return np.concatenate(chunks) if chunks else np.array([])

    def evaluate(epoch):
        result = {}
        score_dump = {}
        for name, (real_wavs, fake_wavs) in val_sets.items():
            real_scores, fake_scores = predict(real_wavs), predict(fake_wavs)
            score_dump[name + "_real"] = real_scores
            score_dump[name + "_fake"] = fake_scores
            value, threshold = eer_and_threshold(real_scores, fake_scores)
            result[name] = round(value, 4)
            result[name + "_threshold"] = round(threshold, 4)
            result[name + "_real_fp@0.5"] = round(float(np.mean(real_scores >= .5)), 4)
        result["eligible"] = bool(
            result["ko_clean"] < .10 and result["ko_clean_real_fp@0.5"] < .03
            and result["ko_noise"] < .15 and result["ko_phone"] < .15
            and result["unseen_clean"] < .10
            and result["unseen_noise"] < .15 and result["unseen_phone"] < .15
            and result["unseen_clean_real_fp@0.5"] < .05)
        # Calibration must be fitted later on ASV/Korean scores only and then
        # evaluated on unseen_*; keeping raw scores prevents holdout leakage.
        np.savez_compressed(WORK / f"val_scores_epoch_{epoch}.npz", **score_dump)
        return result

    log(f"train={len(train)} fine-tuning")
    best = None
    for epoch in range(EPOCHS):
        model.train()
        random.Random(236749 + epoch).shuffle(train)
        opt.zero_grad()
        total = batches = 0
        for start in range(0, len(train), BATCH):
            items = train[start:start+BATCH]
            audio = np.stack([fit(cascade(w, SR)) for w, _ in items]).astype(np.float32)
            labels = torch.tensor([y for _, y in items], dtype=torch.float32, device=DEV)
            loss = loss_fn(model(torch.from_numpy(audio).to(DEV)), labels) / ACCUM
            loss.backward()
            total += float(loss) * ACCUM
            batches += 1
            if batches % ACCUM == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step(); opt.zero_grad()
            if batches % 100 == 0:
                ST["progress"] = f"ep{epoch} {start}/{len(train)} loss={total/batches:.4f}"
                save()
        metrics = evaluate(epoch)
        metrics.update(epoch=epoch, loss=round(total/max(1, batches), 4))
        ST["epochs"].append(metrics); save(); log(f"ep{epoch} {metrics}")
        # Preserve every epoch: a checkpoint with excellent ranking/EER can be
        # calibrated later even when its raw 0.5 operating point misses the FP gate.
        state = {k: (v.half() if v.is_floating_point() else v)
                 for k, v in model.state_dict().items()}
        payload = {"model": state, "arch": "xlsr_aasist_bce_lofo_v4",
                   "fp16": True, "gate": metrics,
                   "holdout_family": HOLDOUT}
        torch.save(payload, WORK / f"epoch_{epoch}.pt")
        if metrics["eligible"]:
            best = metrics
            torch.save(payload, WORK / "eligible.pt")
    ST["best_eligible"] = best
    ST["stage"] = "DONE_ELIGIBLE" if best else "DONE_REJECTED"
    save(); log(ST["stage"])


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        ST.update(stage="ERROR", err=str(exc)[:500],
                  tb=traceback.format_exc()[-3000:])
        save()
        raise
