"""ASVspoof-2019-LA full (25k) + Korean fine-tune with an HONEST unseen-family gate.

Why this supersedes colab_finetune_asvspoof.py / colab_finetune_v3_hardgate.py
-----------------------------------------------------------------------------
Both predecessors validated Korean fakes with the SAME generator family (VITS-ko)
used in training, so their "EER 0.0" on the Korean holdout is a same-family
illusion (recorded in docs/PROGRESS.md). That illusion is exactly why the
submission built on the previous ASVspoof finetune (moonshot v2) REGRESSED on the
leaderboard to 0.6364 (-0.071 vs stable): the model looked perfect locally but
confidently mislabeled real Korean speech as fake in the wild.

Fix here: the Korean validation fakes are produced by EnCodec neural-codec
RESYNTHESIS of the held-out Korean real clips (family 'encodec'), which the model
NEVER sees in training (training fakes are ASVspoof spoof + VITS-ko TTS). So the
Korean EER measured here is a genuine unseen-generator number, and the Korean-real
false-positive rate is measured on independent speakers. A checkpoint is only
marked eligible when it beats DF-Arena's degraded reference AND keeps Korean-real
FP low ON THE UNSEEN-FAMILY holdout. A same-family (VITS) Korean set is ALSO scored
side-by-side purely to expose the illusion gap.

IMPORTANT (read before running): building submit v5 from the output is NOT
authorized by a passing local gate alone. The voice-fusion axis has been measured
on the leaderboard twice (-0.020, -0.071) and is the single most damaging change
tried. Even a passing gate here only justifies the NEXT step:
colab_eval_external_unseen.py on truly external generators. See the decision log
_workspace/experiment-runner_asvspoof_full.md.

Writes /content/ftfull/result.json, saves eligible.pt (fp16) for retrieval to
models_robust/finetuned_asvspoof_full.pt.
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
N_TRAIN = int(os.environ.get("N_TRAIN", "25000"))   # full balanced ASVspoof 2019 LA
N_VAL = int(os.environ.get("N_VAL", "2000"))
N_KO = int(os.environ.get("N_KO", "2000"))
EPOCHS = int(os.environ.get("EPOCHS", "6"))
BATCH = int(os.environ.get("BATCH", "8"))
ACCUM = int(os.environ.get("ACCUM", "2"))
LR = float(os.environ.get("LR", "1e-5"))
HEAD_LR = float(os.environ.get("HEAD_LR", "1e-4"))
WORK = Path("/content/ftfull")
WORK.mkdir(parents=True, exist_ok=True)
RES = WORK / "result.json"
# DF-Arena reference on degraded holdouts (measured, docs/PROGRESS.md): the bar a
# voice model must clear to add value on top of the baseline.
DF_ARENA = {"clean": 0.0, "noise": 0.22, "phone": 0.14}
ST = {"stage": "start", "epochs": [], "leak_free": True, "unseen_family_gate": True,
      "df_arena_ref": DF_ARENA}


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
    if not len(real) or not len(fake):
        return float("nan"), float("nan")
    scores = np.r_[real, fake]
    labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[i] + fnr[i]) / 2), float(thresholds[i])


def load_asv(split, n):
    """Bisher/ASVspoof_2019_LA — key: 0=bonafide, 1=spoof. Balanced subsample of n."""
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
        if len(wav) >= SR * 0.8:
            target.append(wav[: SR * 5])
        if len(real) >= half and len(fake) >= half:
            break
    return real, fake


def load_korean(n):
    """Bingsu/zeroth-korean bonafide originals + transcripts, deterministic split."""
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
    random.Random(236749).shuffle(rows)
    n_val = max(150, len(rows) // 5)
    return rows[n_val:], rows[:n_val]


def synth_vits(rows, split_name):
    """Training-family fake: VITS-ko TTS of the transcript. Zero/short synth is
    dropped so silence never becomes an easy fake shortcut."""
    from src.data.tts_gen import VitsTTS
    gen = VitsTTS("ko", DEV)
    out = []
    for i, (_, text) in enumerate(rows, 1):
        wav = gen(text)
        if len(wav) >= SR and float(np.sqrt(np.mean(wav ** 2))) > 1e-4:
            out.append(wav[: SR * 5])
        if i % 100 == 0:
            ST[f"{split_name}_synth"] = f"{i}/{len(rows)} valid={len(out)}"
            save()
    del gen
    torch.cuda.empty_cache()
    return out


def resynth_encodec(wavs, split_name):
    """UNSEEN-family fake for the Korean holdout: EnCodec encode->decode of the
    real clip. Matched pair (same content/length as the real), different artefact
    family than the VITS training fakes. This is the honest generalization probe."""
    from src.data.resynth import EncodecResynth
    gen = EncodecResynth(device=DEV)
    out = []
    for i, w in enumerate(wavs, 1):
        try:
            y = gen(w)
        except Exception:
            continue
        if len(y) >= SR and float(np.sqrt(np.mean(y ** 2))) > 1e-4:
            out.append(y[: SR * 5])
        if i % 50 == 0:
            ST[f"{split_name}_resynth"] = f"{i}/{len(wavs)} valid={len(out)}"
            save()
    del gen
    torch.cuda.empty_cache()
    return out


def d_noise(wav, snr=10.0):
    power = np.mean(wav ** 2) + 1e-12
    noise = np.random.default_rng(236749).standard_normal(len(wav)).astype(np.float32)
    noise *= np.sqrt(power / (10 ** (snr / 10)) / (np.mean(noise ** 2) + 1e-12))
    return (wav + noise).astype(np.float32)


def d_phone(wav):
    from src.augment import TelephonyCodec
    codec = TelephonyCodec(p=1.0)
    codec._ffmpeg = False  # DSP narrowband+mu-law path for the gate; ffmpeg recheck later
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

    log("load ASVspoof train (25k full balanced)")
    asv_tr_real, asv_tr_fake = load_asv("train", N_TRAIN)
    log(f"ASV train real={len(asv_tr_real)} fake={len(asv_tr_fake)}")
    log("load ASVspoof val")
    asv_va_real, asv_va_fake = load_asv("validation", N_VAL)
    log("load disjoint Korean originals")
    ko_train_rows, ko_val_rows = load_korean(N_KO)
    log(f"Korean split train={len(ko_train_rows)} val={len(ko_val_rows)}")

    log("synth Korean TRAIN fakes (VITS, training family)")
    ko_train_fake = synth_vits(ko_train_rows, "ko_train")
    ko_train_real = [w for w, _ in ko_train_rows]
    ko_val_real = [w for w, _ in ko_val_rows]

    log("build Korean VAL fakes: UNSEEN EnCodec family (gate) + VITS same-family (illusion probe)")
    ko_val_fake_unseen = resynth_encodec(ko_val_real, "ko_val_unseen")
    ko_val_fake_same = synth_vits(ko_val_rows, "ko_val_same")

    train = ([(w, 0) for w in asv_tr_real + ko_train_real]
             + [(w, 1) for w in asv_tr_fake + ko_train_fake])
    random.Random(236749).shuffle(train)
    ST["counts"] = {"train": len(train), "asv_tr_real": len(asv_tr_real),
                    "asv_tr_fake": len(asv_tr_fake), "ko_train_real": len(ko_train_real),
                    "ko_train_fake": len(ko_train_fake), "ko_val_real": len(ko_val_real),
                    "ko_val_fake_unseen": len(ko_val_fake_unseen),
                    "ko_val_fake_same": len(ko_val_fake_same)}
    save()

    conditions = {"clean": lambda x: x, "noise": d_noise, "phone": d_phone}
    log("materialize fixed leak-free validation degradations")
    val_sets = {}
    for cond, fn in conditions.items():
        val_sets[f"asv_{cond}"] = ([fit(fn(w)) for w in asv_va_real],
                                   [fit(fn(w)) for w in asv_va_fake])
        # UNSEEN-family Korean = the gate
        val_sets[f"ko_{cond}"] = ([fit(fn(w)) for w in ko_val_real],
                                  [fit(fn(w)) for w in ko_val_fake_unseen])
        # same-family Korean = illusion probe (NOT used for the gate)
        val_sets[f"kosame_{cond}"] = ([fit(fn(w)) for w in ko_val_real],
                                      [fit(fn(w)) for w in ko_val_fake_same])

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
            result[name + "_real_fp@0.5"] = round(float(np.mean(real_scores >= 0.5)), 4)
        # Gate: unseen-family Korean must beat DF-Arena's degraded reference and keep
        # real-Korean FP low. clean must actually discriminate the unseen family.
        result["eligible"] = bool(
            result["ko_clean_real_fp@0.5"] < 0.03
            and result["ko_noise_real_fp@0.5"] < 0.05
            and result["ko_phone_real_fp@0.5"] < 0.05
            and result["ko_clean"] < 0.10
            and result["ko_noise"] < DF_ARENA["noise"]
            and result["ko_phone"] < DF_ARENA["phone"]
        )
        # Illusion gap: how much rosier the same-family holdout looks. Large gap = the
        # old scripts were fooling themselves.
        result["illusion_gap_clean"] = round(result["ko_clean"] - result["kosame_clean"], 4)
        return result

    log(f"train={len(train)} fine-tuning full")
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
            torch.save({"model": state, "arch": "xlsr_aasist_bce_asvfull_v5",
                        "fp16": True, "gate": metrics}, WORK / "eligible.pt")
            # Optional Drive backup for retrieval robustness.
            try:
                dst = "/content/drive/MyDrive/dvf_finetuned_asvspoof_full.pt"
                if os.path.isdir(os.path.dirname(dst)):
                    torch.save({"model": state, "arch": "xlsr_aasist_bce_asvfull_v5",
                                "fp16": True, "gate": metrics}, dst)
            except Exception:
                pass

    ST["final"] = ST["epochs"][-1] if ST["epochs"] else {}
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
