"""ROBUST training — the 0.8 thesis: augment-train a model that beats DF-Arena under the
real communication environment (noise/phone) where DF-Arena breaks (EER 0.22/0.14) while
DF-Arena stays perfect on clean/codec.

Data: librispeech real + fakes {VITS-en, SpeechT5, encodec-resynth}. Held out: Bark (unseen
generator) + 25% of clips. Training clips are expanded with default_cascade (RawBoost + RIR
+ white-noise + telephony codec). Validation is scored under {clean, noise, phone} so we
measure DEGRADED EER honestly (clean holdouts are all ~0 = the mistake we keep making).

Reports our model's VOICE-EER per condition and vs DF-Arena's known degraded EER. If our
degraded EER << DF-Arena's, the two are complementary → ensemble is the 0.8 lever.
Writes /content/robust/result.json. Trains light heads on cached XLS-R+WavLM features.
"""
import os, sys, json, traceback
sys.path.insert(0, "/content")
import numpy as np, torch, soundfile as sf, librosa
from pathlib import Path

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000
N_REAL = int(os.environ.get("N_REAL", "200"))
AUG_COPIES = int(os.environ.get("AUG_COPIES", "2"))
EPOCHS = int(os.environ.get("EPOCHS", "60"))
WORK = Path("/content/robust"); WORK.mkdir(parents=True, exist_ok=True)
RES = WORK / "result.json"; ST = {"stage": "start", "epochs": []}
def save(): RES.write_text(json.dumps(ST, default=str))
def log(m): ST["stage"] = m; save(); print(m, flush=True)
save()


def eer(real, fake):
    from sklearn.metrics import roc_curve
    if not len(real) or not len(fake): return float("nan")
    s = np.r_[real, fake]; y = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    fpr, tpr, _ = roc_curve(y, s); fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fnr - fpr))); return float((fpr[i]+fnr[i])/2)


def load_real():
    """Mix English (librispeech, fast) + Korean (fleurs-ko) — the real test is Korean-heavy,
    but robustness comes from augmentation, so we keep both languages for coverage."""
    from datasets import load_dataset
    reals, texts, langs = [], [], []
    n_ko = int(N_REAL * 0.5)
    # Korean first (fleurs-ko, transcript field 'transcription')
    try:
        ds = load_dataset("google/fleurs", "ko_kr", split="train", streaming=True, trust_remote_code=True)
        for ex in ds:
            a = ex.get("audio"); t = (ex.get("transcription") or "").strip()
            if a is None or not t: continue
            w = np.asarray(a["array"], dtype=np.float32)
            if w.ndim > 1: w = w.mean(-1)
            if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
            if len(w) >= SR*1.5: reals.append(w[:SR*5]); texts.append(t); langs.append("ko")
            if len(reals) >= n_ko: break
    except Exception as e:
        log(f"fleurs-ko failed: {str(e)[:60]}")
    # English top-up
    for spec in [("hf-internal-testing/librispeech_asr_dummy", "clean", "validation", False),
                 ("librispeech_asr", "clean", "train.100", True)]:
        name, cfg, split, stream = spec
        try:
            ds = load_dataset(name, cfg, split=split, streaming=stream, trust_remote_code=True)
            for ex in ds:
                a = ex["audio"]; w = np.asarray(a["array"], dtype=np.float32)
                if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
                t = (ex.get("text") or "").strip()
                if len(w) >= SR*1.5 and t:
                    reals.append(w[:SR*5]); texts.append(t.capitalize() if t.isupper() else t); langs.append("en")
                if len(reals) >= N_REAL: break
        except Exception as e:
            log(f"real {name} failed: {str(e)[:60]}")
        if len(reals) >= N_REAL: break
    return reals[:N_REAL], texts[:N_REAL], langs[:N_REAL]


# degradations for validation (match the diagnostic)
def d_noise(w, snr=10.0):
    p = np.mean(w**2)+1e-12; n = np.random.randn(len(w)).astype("float32")
    n *= np.sqrt(p/(10**(snr/10))/(np.mean(n**2)+1e-12)); return (w+n).astype("float32")
def d_phone(w):
    from src.augment import TelephonyCodec
    return d_noise(TelephonyCodec(p=1.0)(w, SR), 15.0)


def main():
    from src.augment import default_cascade
    from src.data.tts_gen import VitsTTS, SpeechT5TTS, BarkTTS
    from src.data.resynth import EncodecResynth
    from src.features import cache_features
    from src.model_fast import FastMultiTask

    log("loading real")
    reals, texts, langs = load_real(); log(f"real {len(reals)} ({langs.count('ko')} ko / {langs.count('en')} en)")

    # ---- fakes (language-aware VITS) ----
    log("gen VITS-ko"); vk = VitsTTS("ko", DEV)
    vits = []
    for t, l in zip(texts, langs):
        vits.append((vk(t) if l == "ko" else None))
    del vk; torch.cuda.empty_cache()
    log("gen VITS-en"); ve = VitsTTS("en", DEV)
    vits = [(ve(t)[:SR*5] if v is None else v[:SR*5]) for v, t in zip(vits, texts)]
    del ve; torch.cuda.empty_cache()
    log("gen SpeechT5"); s5 = SpeechT5TTS(DEV); sp5 = [s5(t)[:SR*5] for t in texts]; del s5; torch.cuda.empty_cache()
    log("gen encodec"); ec = EncodecResynth(device=DEV); enc = [ec(w) for w in reals]; del ec; torch.cuda.empty_cache()
    log("gen Bark (val-only unseen)"); bk = BarkTTS(DEV); bark = [bk(t) for t in texts[:20]]; del bk; torch.cuda.empty_cache()

    # ---- assemble clips: (wav, voice_fake, generator) ----
    clips = ([(w, 0, "real") for w in reals] + [(w, 1, "vits") for w in vits]
             + [(w, 1, "speecht5") for w in sp5] + [(w, 1, "encodec") for w in enc])
    rng = np.random.default_rng(0)
    idx = np.arange(len(clips)); rng.shuffle(idx)
    n_val = int(0.25 * len(idx)); val_i = set(idx[:n_val].tolist())
    train_clips = [clips[i] for i in range(len(clips)) if i not in val_i]
    val_clips = [clips[i] for i in range(len(clips)) if i in val_i]
    # add Bark to val as unseen generator
    val_clips += [(w, 1, "bark_UNSEEN") for w in bark]
    log(f"train {len(train_clips)} val {len(val_clips)}")

    # ---- training set with augmentation expansion ----
    casc = default_cascade(SR)
    tr_wavs, tr_lab = [], []
    for w, lab, gen in train_clips:
        tr_wavs.append(w); tr_lab.append(lab)                    # clean
        for _ in range(AUG_COPIES):
            try: tr_wavs.append(casc(w, SR).astype("float32"))
            except Exception: tr_wavs.append(w)
            tr_lab.append(lab)
    log(f"train examples after aug {len(tr_wavs)}")

    # ---- validation sets per degradation ----
    conds = {"clean": lambda w: w, "noise": d_noise, "phone": d_phone}
    val_by_cond = {c: ([fn(w) for (w, _, _) in val_clips], [lab for (_, lab, _) in val_clips],
                       [gen for (_, _, gen) in val_clips]) for c, fn in conds.items()}

    # ---- features (XLS-R + WavLM) ----
    BACKBONES = ["facebook/wav2vec2-xls-r-300m", "microsoft/wavlm-base-plus"]
    def feats_of(wavs):
        return [torch.from_numpy(cache_features(bb, wavs, DEV, 16000)).to(DEV) for bb in BACKBONES]
    log("features: train")
    tr_feats = feats_of(tr_wavs)
    log("features: val")
    val_feats = {c: feats_of(v[0]) for c, v in val_by_cond.items()}

    y = torch.tensor(tr_lab, dtype=torch.long, device=DEV)
    specs = [(f.shape[1], f.shape[2]) for f in tr_feats]
    model = FastMultiTask(speech_specs=specs, hid=256, music_spec=None, dropout=0.3).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)

    def voice_prob(feats_list):
        with torch.no_grad():
            o = model.predict([f for f in feats_list], None)
        return o["voice_fake"].cpu().numpy()

    def eval_all():
        out = {}
        for c, (wavs, labs, gens) in val_by_cond.items():
            vf = voice_prob(val_feats[c]); labs = np.array(labs); gens = np.array(gens)
            real_s = vf[labs == 0]
            out[c] = round(eer(real_s, vf[labs == 1]), 4)
            # unseen Bark separately
            bmask = gens == "bark_UNSEEN"
            if bmask.any():
                out[f"{c}_barkUNSEEN"] = round(eer(real_s, vf[bmask]), 4)
        return out

    log("training")
    B = 64; n = len(tr_wavs)
    tr_idx = torch.arange(n, device=DEV)
    for ep in range(EPOCHS):
        model.train(); perm = tr_idx[torch.randperm(n, device=DEV)]
        for j in range(0, n, B):
            bi = perm[j:j+B]
            sp = [f[bi] for f in tr_feats]
            tgt = {"file_fake": y[bi], "voice_fake": y[bi], "voice_fake_mask": torch.ones_like(y[bi]).bool(),
                   "music_fake": torch.zeros_like(y[bi]), "music_fake_mask": torch.zeros_like(y[bi]).bool(),
                   "voice_present": torch.ones_like(y[bi]), "music_present": torch.zeros_like(y[bi])}
            loss = model(sp, None, tgt)["loss"]
            opt.zero_grad(); loss.backward(); opt.step()
        if ep % 10 == 0 or ep == EPOCHS-1:
            model.eval(); m = eval_all(); m["epoch"] = ep; m["loss"] = round(float(loss), 4)
            ST["epochs"].append(m); save(); log(f"ep{ep} {m}")

    ck = {"model": model.state_dict(), "speech_specs": specs, "backbones": BACKBONES, "hid": 256}
    torch.save(ck, WORK/"robust_heads.pt")
    ST["final"] = ST["epochs"][-1] if ST["epochs"] else {}
    ST["DF_ARENA_degraded_ref"] = {"clean": 0.0, "noise": 0.22, "phone": 0.14}
    ST["stage"] = "DONE"; save(); log("DONE")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        ST["stage"] = "ERROR"; ST["err"] = str(e)[:300]; ST["tb"] = traceback.format_exc()[-1800:]; save(); raise
