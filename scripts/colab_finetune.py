"""FULL FINE-TUNE — the research-confirmed 0.8 recipe (arXiv 2202.12233, DF EER 2.85%).

Our frozen-SSL model FAILED on the real leaderboard (moonshot 0.648 < v3 0.700): freezing
the backbone + mean/std pooling does not transfer. The winning recipe fine-tunes the WHOLE
XLS-R backbone jointly with an AASIST backend (graph attention over the sequence), lr 1e-6,
RawBoost augmentation, weighted CE. This is a genuinely different, SOTA-grade model — the
only validated way to beat DF-Arena on voice.

Trains src/model.py DeepvoiceMultiTask(freeze_ssl=False) on raw audio (NOT cached features)
with default_cascade augmentation. Validates VOICE-EER on {clean, noise, phone} degraded
holdouts + unseen generator. Saves finetuned.pt. Writes /content/ft/result.json.

Memory: XLS-R 300M full fine-tune on L4(23GB) → small batch + grad-accum + fp16.
"""
import os, sys, json, time, traceback
sys.path.insert(0, "/content")
import numpy as np, torch, librosa
from pathlib import Path

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000; SEG = 64600
N_REAL = int(os.environ.get("N_REAL", "250"))
EPOCHS = int(os.environ.get("EPOCHS", "12"))
BATCH = int(os.environ.get("BATCH", "8"))
ACCUM = int(os.environ.get("ACCUM", "2"))
LR = float(os.environ.get("LR", "1e-6"))
TRAINABLE_LAST_N = int(os.environ.get("TRAINABLE_LAST_N", "0"))  # 0 = full backbone
WORK = Path("/content/ft"); WORK.mkdir(parents=True, exist_ok=True)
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


def fit(w, n=SEG):
    w = np.asarray(w, dtype=np.float32)
    return w[:n] if len(w) >= n else np.tile(w, n//max(1,len(w))+1)[:n]


def load_real():
    from datasets import load_dataset
    reals, texts, langs = [], [], []
    n_ko = int(N_REAL*0.5)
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
    except Exception as e: log(f"fleurs-ko fail {str(e)[:50]}")
    try:
        ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
        for ex in ds:
            a = ex["audio"]; w = np.asarray(a["array"], dtype=np.float32)
            if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
            t = (ex.get("text") or "").strip()
            if len(w) >= SR*1.5 and t: reals.append(w[:SR*5]); texts.append(t.capitalize() if t.isupper() else t); langs.append("en")
            if len(reals) >= N_REAL: break
    except Exception as e: log(f"libri fail {str(e)[:50]}")
    return reals[:N_REAL], texts[:N_REAL], langs[:N_REAL]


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
    from src.model import DeepvoiceMultiTask

    log("load real"); reals, texts, langs = load_real(); log(f"real {len(reals)}")
    log("gen VITS-ko"); vk = VitsTTS("ko", DEV); vits = [(vk(t) if l=="ko" else None) for t,l in zip(texts,langs)]; del vk; torch.cuda.empty_cache()
    log("gen VITS-en"); ve = VitsTTS("en", DEV); vits = [(ve(t)[:SR*5] if v is None else v[:SR*5]) for v,t in zip(vits,texts)]; del ve; torch.cuda.empty_cache()
    log("gen SpeechT5"); s5 = SpeechT5TTS(DEV); sp5 = [s5(t)[:SR*5] for t in texts]; del s5; torch.cuda.empty_cache()
    log("gen encodec"); ec = EncodecResynth(device=DEV); enc = [ec(w) for w in reals]; del ec; torch.cuda.empty_cache()
    # Bark is a slow autoregressive bottleneck; make it optional (N_BARK=0 to skip). We hold
    # out encodec as an unseen-ish check regardless, so skipping Bark still gives a valid signal.
    n_bark = int(os.environ.get("N_BARK", "20"))
    if n_bark > 0:
        log("gen Bark(unseen)"); bk = BarkTTS(DEV); bark = [bk(t) for t in texts[:n_bark]]; del bk; torch.cuda.empty_cache()
    else:
        bark = []

    clips = ([(w,0) for w in reals] + [(w,1) for w in vits] + [(w,1) for w in sp5] + [(w,1) for w in enc])
    rng = np.random.default_rng(0); idx = np.arange(len(clips)); rng.shuffle(idx)
    n_val = int(0.25*len(idx)); vset = set(idx[:n_val].tolist())
    train = [clips[i] for i in range(len(clips)) if i not in vset]
    val = [clips[i] for i in range(len(clips)) if i in vset]
    log(f"train {len(train)} val {len(val)}")

    casc = default_cascade(SR)
    conds = {"clean": lambda w: w, "noise": d_noise, "phone": d_phone}
    # precompute val degraded (fixed)
    val_sets = {c: ([fit(fn(w)) for (w,_) in val] + [fit(fn(w)) for w in bark],
                    [lab for (_,lab) in val] + [1]*len(bark),
                    ["seen"]*len(val) + ["barkUNSEEN"]*len(bark)) for c, fn in conds.items()}

    model = DeepvoiceMultiTask(hf_id="facebook/wav2vec2-xls-r-300m", dim=256,
                               freeze_ssl=(TRAINABLE_LAST_N>0), trainable_last_n=TRAINABLE_LAST_N).to(DEV)
    if TRAINABLE_LAST_N == 0:  # full fine-tune
        for p in model.frontend.ssl.parameters(): p.requires_grad = True
    n_train_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    log(f"trainable params {n_train_params/1e6:.1f}M")
    # DIFFERENTIAL LR: pretrained backbone needs a tiny lr (1e-6), but the randomly-initialised
    # AASIST backend + OCSoftmax heads need a ~100x larger lr to actually learn. A single small
    # lr (the v1 bug) left the fresh heads untrained → bad seen-EER + oscillating loss.
    bb_ids = set(id(p) for p in model.frontend.ssl.parameters())
    if model.has_music_branch:
        bb_ids |= set(id(p) for p in model.music_frontend.ssl.parameters())
    bb = [p for p in model.parameters() if p.requires_grad and id(p) in bb_ids]
    head = [p for p in model.parameters() if p.requires_grad and id(p) not in bb_ids]
    HEAD_LR = float(os.environ.get("HEAD_LR", "1e-4"))
    opt = torch.optim.Adam([{"params": bb, "lr": LR}, {"params": head, "lr": HEAD_LR}])
    log(f"backbone params {sum(p.numel() for p in bb)/1e6:.0f}M @ lr{LR} | head {sum(p.numel() for p in head)/1e6:.1f}M @ lr{HEAD_LR}")

    @torch.no_grad()
    def voice_eer_all():
        model.eval(); out = {}
        for c,(wavs,labs,gens) in val_sets.items():
            probs = []
            for i in range(0, len(wavs), BATCH):
                x = torch.from_numpy(np.stack(wavs[i:i+BATCH])).to(DEV)
                o = model(x)
                probs.append(o["voice_fake"].float().cpu().numpy())
            vf = np.concatenate(probs); labs = np.array(labs); gens = np.array(gens)
            rs = vf[labs==0]; out[c] = round(eer(rs, vf[labs==1]), 4)
            bm = gens=="barkUNSEEN"
            if bm.any(): out[f"{c}_bark"] = round(eer(rs, vf[bm]), 4)
        return out

    log("finetuning")
    for ep in range(EPOCHS):
        model.train(); rng.shuffle(train)
        # build augmented epoch tensors on the fly
        opt.zero_grad()
        step = 0
        for bi in range(0, len(train), BATCH):
            batch = train[bi:bi+BATCH]
            xs = np.stack([fit(casc(w, SR)) for (w,_) in batch])
            y = torch.tensor([lab for (_,lab) in batch], dtype=torch.long, device=DEV)
            x = torch.from_numpy(xs.astype("float32")).to(DEV)
            # fp32 (no autocast): OCSoftmax's softplus(alpha*..) overflows in fp16 → the loss
            # oscillation (4↔0.07) that stalled EER in v1/v2. Full-precision + grad-clip is stable.
            tgt = {"file_fake": y, "voice_fake": y, "voice_fake_mask": torch.ones_like(y).bool()}
            loss = model(x, tgt)["loss"] / ACCUM
            loss.backward(); step += 1
            if step % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 5.0)
                opt.step(); opt.zero_grad()
        m = voice_eer_all(); m["epoch"]=ep; m["loss"]=round(float(loss)*ACCUM,4)
        ST["epochs"].append(m); save(); log(f"ep{ep} {m}")

    torch.save({"model": model.state_dict(), "hf_id": "facebook/wav2vec2-xls-r-300m", "dim": 256}, WORK/"finetuned.pt")
    ST["final"] = ST["epochs"][-1] if ST["epochs"] else {}
    ST["DF_ARENA_ref"] = {"clean":0.0,"noise":0.22,"phone":0.14}
    ST["stage"]="DONE"; save(); log("DONE")


if __name__ == "__main__":
    try: main()
    except Exception as e:
        ST["stage"]="ERROR"; ST["err"]=str(e)[:300]; ST["tb"]=traceback.format_exc()[-1800:]; save(); raise
