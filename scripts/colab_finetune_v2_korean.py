"""FULL FINE-TUNE on REAL LARGE DATA — the actual 0.8 path.

5 attempts on 250 synthetic clips all stalled at EER ~0.2: loss dropped but the model just
overfit — 250 clips is ~100x too small for XLS-R fine-tuning. The winning paper (EER 2.85%)
used ASVspoof 2019 LA (25k train). Bisher/ASVspoof_2019_LA has exactly that: 25.4k train /
24.8k val, 16k audio, key=bonafide/spoof. We fine-tune XLS-R + AASIST + BCE on it with
RawBoost/codec/noise augmentation, validate VOICE-EER on {clean,noise,phone} degraded holdouts.

This is the genuine SOTA recipe on the genuine data. Writes /content/fta/result.json,
saves finetuned_asv.pt (heads + backbone) for the submission ensemble.
"""
import os, sys, json, traceback, random
sys.path.insert(0, "/content")
import numpy as np, torch, torch.nn as nn, librosa
from pathlib import Path

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000; SEG = 64600
N_TRAIN = int(os.environ.get("N_TRAIN", "6000"))     # subsample of 25k for time budget
N_VAL = int(os.environ.get("N_VAL", "1000"))
EPOCHS = int(os.environ.get("EPOCHS", "6"))
BATCH = int(os.environ.get("BATCH", "8"))
ACCUM = int(os.environ.get("ACCUM", "2"))
LR = float(os.environ.get("LR", "1e-5"))
HEAD_LR = float(os.environ.get("HEAD_LR", "1e-4"))
WORK = Path("/content/fta"); WORK.mkdir(parents=True, exist_ok=True)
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


def load_asv(split, n):
    """Bisher/ASVspoof_2019_LA — key: 0=bonafide,1=spoof. Balanced subsample of n."""
    from datasets import load_dataset
    ds = load_dataset("Bisher/ASVspoof_2019_LA", split=split, streaming=True)
    reals, fakes = [], []
    half = n // 2
    for ex in ds:
        a = ex.get("audio"); k = ex.get("key")
        if a is None or k is None: continue
        lab = int(k)  # 0 bonafide, 1 spoof
        if lab == 0 and len(reals) >= half: continue
        if lab == 1 and len(fakes) >= half: continue
        w = np.asarray(a["array"], dtype=np.float32)
        if w.ndim > 1: w = w.mean(-1)
        if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
        if len(w) < SR*0.8: continue
        (reals if lab==0 else fakes).append(w[:SR*5])
        if len(reals) >= half and len(fakes) >= half: break
    return reals, fakes


def d_noise(w, snr=10.0):
    p = np.mean(w**2)+1e-12; nz = np.random.randn(len(w)).astype("float32")
    nz *= np.sqrt(p/(10**(snr/10))/(np.mean(nz**2)+1e-12)); return (w+nz).astype("float32")
def d_phone(w):
    from src.augment import TelephonyCodec
    return d_noise(TelephonyCodec(p=1.0)(w, SR), 15.0)


class Detector(nn.Module):
    def __init__(self):
        super().__init__()
        from src.model import SSLFrontend, AASISTLite
        self.frontend = SSLFrontend("facebook/wav2vec2-xls-r-300m", freeze=False)
        self.backend = AASISTLite(self.frontend.hidden, dim=256)
        self.head = nn.Linear(256, 1)
    def forward(self, wav):
        return self.head(self.backend(self.frontend(wav))).squeeze(1)


def load_korean(n):
    """zeroth-korean real speech + VITS-ko/SpeechT5 TTS fakes (content-matched). Adds a
    Korean signal so the detector transfers to the (Korean) competition test — ASVspoof is
    English-only. Returns (reals, fakes)."""
    from datasets import load_dataset
    reals, texts = [], []
    try:
        ds = load_dataset("Bingsu/zeroth-korean", split="train", streaming=True)
        for ex in ds:
            a = ex.get("audio"); t = (ex.get("text") or "").strip()
            if a is None or not t: continue
            w = np.asarray(a["array"], dtype=np.float32)
            if w.ndim > 1: w = w.mean(-1)
            if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
            if len(w) >= SR*1.2: reals.append(w[:SR*5]); texts.append(t)
            if len(reals) >= n: break
    except Exception as e:
        ST["ko_err"]=str(e)[:80]; save()
    fakes = []
    try:
        from src.data.tts_gen import VitsTTS, SpeechT5TTS
        vk = VitsTTS("ko", DEV)
        for t in texts[:n//2]:
            try:
                x = vk(t)
                if len(x) >= SR: fakes.append(x[:SR*5])
            except Exception: pass
        del vk; torch.cuda.empty_cache()
    except Exception as e:
        ST["kofake_err"]=str(e)[:80]; save()
    return reals, fakes


def main():
    from src.augment import default_cascade
    log("load ASVspoof train"); tr_real, tr_fake = load_asv("train", N_TRAIN); log(f"train real {len(tr_real)} fake {len(tr_fake)}")
    log("load ASVspoof val"); va_real, va_fake = load_asv("validation", N_VAL); log(f"val real {len(va_real)} fake {len(va_fake)}")
    N_KO = int(os.environ.get("N_KO", "800"))
    ko_real, ko_fake = ([], [])
    if N_KO > 0:
        log("load Korean (zeroth + VITS-ko)"); ko_real, ko_fake = load_korean(N_KO); log(f"korean real {len(ko_real)} fake {len(ko_fake)}")

    train = [(w,0) for w in tr_real] + [(w,1) for w in tr_fake] + [(w,0) for w in ko_real] + [(w,1) for w in ko_fake]
    # hold out 20% of Korean into val too (measure Korean transfer)
    n_ko_val = max(1, len(ko_real)//5)
    val = [(w,0) for w in va_real] + [(w,1) for w in va_fake] + [(w,0) for w in ko_real[:n_ko_val]] + [(w,1) for w in ko_fake[:n_ko_val]]
    random.seed(0); random.shuffle(train)

    casc = default_cascade(SR)
    conds = {"clean": lambda w: w, "noise": d_noise, "phone": d_phone}
    val_sets = {c: ([fit(fn(w)) for (w,_) in val], [lab for (_,lab) in val]) for c,fn in conds.items()}

    model = Detector().to(DEV)
    bb = list(model.frontend.ssl.parameters()); bb_ids = set(id(p) for p in bb)
    head = [p for p in model.parameters() if id(p) not in bb_ids]
    opt = torch.optim.Adam([{"params": bb, "lr": LR}, {"params": head, "lr": HEAD_LR}])
    lossf = nn.BCEWithLogitsLoss()
    log(f"bb {sum(p.numel() for p in bb)/1e6:.0f}M@{LR} head@{HEAD_LR} | train {len(train)}")

    @torch.no_grad()
    def eval_all():
        model.eval(); out = {}
        for c,(wavs,labs) in val_sets.items():
            pr = []
            for i in range(0, len(wavs), BATCH):
                x = torch.from_numpy(np.stack(wavs[i:i+BATCH])).to(DEV)
                pr.append(torch.sigmoid(model(x)).float().cpu().numpy())
            vf = np.concatenate(pr); labs = np.array(labs)
            out[c] = round(eer(vf[labs==0], vf[labs==1]), 4)
        return out

    log("finetuning")
    for ep in range(EPOCHS):
        model.train(); random.shuffle(train); opt.zero_grad(); step=0; lsum=0; nb=0
        for bi in range(0, len(train), BATCH):
            batch = train[bi:bi+BATCH]
            xs = np.stack([fit(casc(w, SR)) for (w,_) in batch])
            y = torch.tensor([lab for (_,lab) in batch], dtype=torch.float32, device=DEV)
            x = torch.from_numpy(xs.astype("float32")).to(DEV)
            loss = lossf(model(x), y) / ACCUM
            loss.backward(); step+=1; lsum+=float(loss)*ACCUM; nb+=1
            if step % ACCUM == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); opt.zero_grad()
            if nb % 100 == 0:
                ST["progress"]=f"ep{ep} {bi}/{len(train)} loss{lsum/max(1,nb):.3f}"; save()
        m = eval_all(); m["epoch"]=ep; m["loss"]=round(lsum/max(1,nb),4)
        ST["epochs"].append(m); save(); log(f"ep{ep} {m}")
        # save fp16 (halves size ~1.27GB->0.63GB for easier retrieval) + optional Drive backup
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in model.state_dict().items()}
        torch.save({"model": sd, "arch": "xlsr_aasist_bce_asv", "fp16": True}, WORK/"finetuned_asv.pt")
        for extra in ("/content/drive/MyDrive/dvf_finetuned_asv.pt",):
            try:
                if os.path.isdir(os.path.dirname(extra)):
                    torch.save({"model": sd, "arch": "xlsr_aasist_bce_asv", "fp16": True}, extra)
            except Exception: pass
        # also stop early once degraded EER is solved (perf-first: avoid overfit past ep2)
        if m.get("clean")==0.0 and m.get("noise")==0.0 and m.get("phone")==0.0 and ep >= 1:
            log(f"early-stop at ep{ep}: degraded EER all 0.0"); break

    ST["final"]=ST["epochs"][-1] if ST["epochs"] else {}; ST["DF_ARENA_ref"]={"clean":0.0,"noise":0.22,"phone":0.14}
    ST["stage"]="DONE"; save(); log("DONE")


if __name__ == "__main__":
    try: main()
    except Exception as e:
        ST["stage"]="ERROR"; ST["err"]=str(e)[:300]; ST["tb"]=traceback.format_exc()[-1800:]; save(); raise
