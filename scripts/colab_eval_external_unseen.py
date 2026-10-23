"""External evaluation only: six unseen commercial/open TTS families.

The dataset is never used for fitting or calibration.  Compare hardgate epochs 2/4 on
clean, noise, DSP-phone, and a smaller real-ffmpeg phone subset.  Results are written to
/content/external_eval/result.json.
"""
import io, json, os, subprocess, sys, tempfile, traceback
from pathlib import Path

# Keep local execution and Colab execution equivalent.  Importing via the
# process cwd is fragile because launchers/notebooks may change directories.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
if Path("/content/src").is_dir():
    sys.path.insert(0, "/content")
import librosa
import numpy as np
import torch
import torch.nn as nn

DEV = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
SR, SEG, BATCH = 16000, 64600, 8
N_PER_CLASS = int(os.environ.get("N_PER_CLASS", "500"))
FAMILY_CAP = int(os.environ.get("FAMILY_CAP", "60"))
WORK = Path(os.environ.get("EVAL_WORK", "/content/external_eval"))
WORK.mkdir(exist_ok=True)
RES = WORK / "result.json"
STATE = {"stage": "start", "dataset": "garystafford/deepfake-audio-detection", "results": {}}


def save():
    tmp = RES.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATE, default=str))
    tmp.replace(RES)


def log(message):
    STATE["stage"] = message
    save()
    print(message, flush=True)


def fit(wav):
    wav = np.asarray(wav, np.float32)
    if not len(wav):
        return np.zeros(SEG, np.float32)
    return wav[:SEG] if len(wav) >= SEG else np.tile(wav, SEG // len(wav) + 1)[:SEG]


def read_audio(audio):
    if hasattr(audio, "get_all_samples"):
        samples = audio.get_all_samples()
        wav = samples.data.detach().cpu().numpy().astype(np.float32)
        rate = int(samples.sample_rate)
        path = str(getattr(audio, "path", "") or getattr(audio, "_path", "") or "")
    elif "array" in audio:
        wav = np.asarray(audio["array"], np.float32)
        rate = int(audio["sampling_rate"])
        path = str(audio.get("path") or "")
    else:
        import soundfile as sf
        path = str(audio.get("path") or "")
        source = io.BytesIO(audio["bytes"]) if audio.get("bytes") is not None else path
        wav, rate = sf.read(source, dtype="float32", always_2d=False)
    if wav.ndim > 1:
        # torchcodec returns [channels, time], while legacy datasets commonly
        # returned [time, channels].  Mono is the normal case here.
        wav = wav.mean(0) if wav.shape[0] <= 8 else wav.mean(-1)
    if rate != SR:
        wav = librosa.resample(wav, orig_sr=rate, target_sr=SR)
    return wav, path


def family(path):
    name = Path(path).name.lower()
    return {"el_": "elevenlabs", "hg_": "kokoro", "hu_": "hume",
            "lv_": "luvvoice", "po_": "polly", "sp_": "speechify"}.get(name[:3], "unknown")


def noise(wav, snr=10):
    rng = np.random.default_rng(236749)
    n = rng.standard_normal(len(wav)).astype(np.float32)
    p = np.mean(wav ** 2) + 1e-12
    n *= np.sqrt(p / (10 ** (snr / 10)) / (np.mean(n ** 2) + 1e-12))
    return (wav + n).astype(np.float32)


def phone_dsp(wav):
    from src.augment import TelephonyCodec
    op = TelephonyCodec(p=1.0)
    op._ffmpeg = False
    return op(wav, SR)


def phone_ffmpeg(wav):
    from src.augment import TelephonyCodec
    op = TelephonyCodec(p=1.0, codecs=("gsm", "g711"))
    return op(wav, SR)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        from src.model import AASISTLite, SSLFrontend
        self.frontend = SSLFrontend("facebook/wav2vec2-xls-r-300m", freeze=False)
        self.backend = AASISTLite(self.frontend.hidden, dim=256)
        self.head = nn.Linear(256, 1)

    def forward(self, wav):
        return self.head(self.backend(self.frontend(wav))).squeeze(1)


def eer(real, fake):
    from sklearn.metrics import roc_curve
    labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    scores = np.r_[real, fake]
    fpr, tpr, thresholds = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2), float(thresholds[i])


@torch.no_grad()
def score(model, wavs):
    model.eval()
    output = []
    for start in range(0, len(wavs), BATCH):
        x = torch.from_numpy(np.stack([fit(w) for w in wavs[start:start+BATCH]])).to(DEV)
        output.extend(torch.sigmoid(model(x)).float().cpu().numpy().tolist())
    return np.asarray(output)


def metrics(model, real, fake, families, transform, limit=None):
    if limit:
        real, fake, families = real[:limit], fake[:limit], families[:limit]
    real_scores = score(model, [transform(w) for w in real])
    fake_scores = score(model, [transform(w) for w in fake])
    value, threshold = eer(real_scores, fake_scores)
    result = {"eer": round(value, 4), "eer_threshold": round(threshold, 5),
              "real_fp@0.5": round(float(np.mean(real_scores >= 0.5)), 4),
              "real_p95": round(float(np.quantile(real_scores, .95)), 5),
              "fake_fn@0.5": round(float(np.mean(fake_scores < 0.5)), 4)}
    families = np.asarray(families)
    for fam in sorted(set(families)):
        mask = families == fam
        if mask.sum():
            fam_eer, _ = eer(real_scores, fake_scores[mask])
            result[f"eer_{fam}"] = round(fam_eer, 4)
            result[f"n_{fam}"] = int(mask.sum())
    return result


def main():
    from datasets import Audio, load_dataset
    log("load external unseen dataset")
    ds = load_dataset("garystafford/deepfake-audio-detection", split="train")
    # Avoid a torchcodec binary dependency; decode parquet audio bytes with soundfile.
    ds = ds.cast_column("audio", Audio(decode=False))
    # Select by metadata first. The dataset is ordered by family, so taking the
    # first N fakes silently evaluates almost only ElevenLabs.
    real_idx, fake_idx = [], {}
    for i, ex in enumerate(ds):
        if int(ex["label"]) == 0:
            real_idx.append(i)
        else:
            fam = family(ex["audio"].get("path") or "")
            fake_idx.setdefault(fam, []).append(i)
    selected_fake = []
    for fam, indices in sorted(fake_idx.items()):
        # Even spacing covers each family rather than only its earliest files.
        take = min(FAMILY_CAP, len(indices))
        positions = np.linspace(0, len(indices) - 1, take, dtype=int)
        selected_fake.extend((indices[p], fam) for p in positions)
    max_total = min(N_PER_CLASS, len(selected_fake))
    selected_fake = selected_fake[:max_total]
    real_take = min(max_total, len(real_idx))
    real_positions = np.linspace(0, len(real_idx) - 1, real_take, dtype=int)

    real, fake, families = [], [], []
    for i in (real_idx[p] for p in real_positions):
        wav, _ = read_audio(ds[int(i)]["audio"])
        if len(wav) >= SR:
            real.append(wav[:SR*13])
    for i, fam in selected_fake:
        wav, _ = read_audio(ds[int(i)]["audio"])
        if len(wav) >= SR:
            fake.append(wav[:SR*13])
            families.append(fam)
    STATE["counts"] = {"real": len(real), "fake": len(fake),
                       "families": {f: families.count(f) for f in sorted(set(families))}}
    save()

    checkpoints = {
        2: os.environ.get("EP2_CKPT", "/content/hardgate/eligible_ep2.pt"),
        4: os.environ.get("EP4_CKPT", "/content/hardgate/eligible.pt"),
    }
    epochs_to_eval = [int(x) for x in os.environ.get("EPOCHS_TO_EVAL", "2,4").split(",") if x]
    for epoch in epochs_to_eval:
        checkpoint = checkpoints[epoch]
        log(f"load epoch {epoch}")
        model = Detector().to(DEV)
        ck = torch.load(checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"], strict=True)
        model.float().to(DEV).eval()
        epoch_result = {}
        available = {"clean": (lambda x: x, None),
                     "noise10": (noise, None),
                     "phone_dsp": (phone_dsp, None),
                     "phone_ffmpeg": (phone_ffmpeg, 100)}
        conditions = [x for x in os.environ.get(
            "CONDITIONS", "clean,noise10,phone_dsp,phone_ffmpeg").split(",") if x]
        for name in conditions:
            transform, limit = available[name]
            log(f"epoch {epoch} {name}")
            epoch_result[name] = metrics(model, real, fake, families, transform, limit)
            STATE["results"][f"ep{epoch}"] = epoch_result
            save()
        del model
        torch.cuda.empty_cache()
    STATE["stage"] = "DONE"
    save()
    print(json.dumps(STATE), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        STATE.update(stage="ERROR", error=str(exc)[:500], traceback=traceback.format_exc()[-3000:])
        save()
        raise
