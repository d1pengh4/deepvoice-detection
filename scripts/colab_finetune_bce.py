"""FULL FINE-TUNE v4 — stable BCE head (OCSoftmax caused loss oscillation 4<->0.04 that
stalled EER at ~0.24 across 3 attempts). Uses XLS-R backbone (fine-tuned, lr 1e-6) +
AASISTLite (graph attention) + a plain Linear->BCE voice head (lr 1e-4), fp32, grad-clip.
This is the standard, stable spoof-detection setup (2-class CE), matching how the winning
ASVspoof systems actually train. Validates VOICE-EER on {clean,noise,phone} degraded holdouts.

Writes /content/ftb/result.json, saves finetuned_bce.pt.
"""
import os, sys, json, traceback
sys.path.insert(0, "/content")
import numpy as np, torch, torch.nn as nn, librosa
from pathlib import Path

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SR = 16000; SEG = 64600
N_REAL = int(os.environ.get("N_REAL", "250"))
EPOCHS = int(os.environ.get("EPOCHS", "25"))
BATCH = int(os.environ.get("BATCH", "6"))
ACCUM = int(os.environ.get("ACCUM", "3"))
LR = float(os.environ.get("LR", "1e-6"))
HEAD_LR = float(os.environ.get("HEAD_LR", "1e-4"))
WORK = Path("/content/ftb"); WORK.mkdir(parents=True, exist_ok=True)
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
    except Exception as e: log(f"ko fail {str(e)[:40]}")
    try:
        ds = load_dataset("hf-internal-testing/librispeech_asr_dummy", "clean", split="validation")
        for ex in ds:
            a = ex["audio"]; w = np.asarray(a["array"], dtype=np.float32)
            if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
            t = (ex.get("text") or "").strip()
            if len(w) >= SR*1.5 and t: reals.append(w[:SR*5]); texts.append(t.capitalize() if t.isupper() else t); langs.append("en")
            if len(reals) >= N_REAL: break
    except Exception as e: log(f"en fail {str(e)[:40]}")
    return reals[:N_REAL], texts[:N_REAL], langs[:N_REAL]


def d_noise(w, snr=10.0):
    p = np.mean(w**2)+1e-12; n = np.random.randn(len(w)).astype("float32")
    n *= np.sqrt(p/(10**(snr/10))/(np.mean(n**2)+1e-12)); return (w+n).astype("float32")
def d_phone(w):
    from src.augment import TelephonyCodec
    return d_noise(TelephonyCodec(p=1.0)(w, SR), 15.0)


class Detector(nn.Module):
    """XLS-R (fine-tuned) + AASISTLite + Linear->logit. Plain 2-class BCE."""
    def __init__(self):
        super().__init__()
        from src.model import SSLFrontend, AASISTLite
        self.frontend = SSLFrontend("facebook/wav2vec2-xls-r-300m", freeze=False)
        self.backend = AASISTLite(self.frontend.hidden, dim=256)
        self.head = nn.Linear(256, 1)
    def forward(self, wav):
        emb = self.backend(self.frontend(wav))
        return self.head(emb).squeeze(1)   # logit


def main():
    from src.augment import default_cascade
    from src.data.tts_gen import VitsTTS, SpeechT5TTS
    from src.data.resynth import EncodecResynth

    log("load real"); reals, texts, langs = load_real(); log(f"real {len(reals)}")
    log("gen VITS"); vk = VitsTTS("ko", DEV); vits = [(vk(t) if l=="ko" else None) for t,l in zip(texts,langs)]; del vk; torch.cuda.empty_cache()
    ve = VitsTTS("en", DEV); vits = [(ve(t)[:SR*5] if v is None else v[:SR*5]) for v,t in zip(vits,texts)]; del ve; torch.cuda.empty_cache()
    log("gen SpeechT5"); s5 = SpeechT5TTS(DEV); sp5 = [s5(t)[:SR*5] for t in texts]; del s5; torch.cuda.empty_cache()
    log("gen encodec"); ec = EncodecResynth(device=DEV); enc = [ec(w) for w in reals]; del ec; torch.cuda.empty_cache()

    clips = [(w,0) for w in reals] + [(w,1) for w in vits] + [(w,1) for w in sp5] + [(w,1) for w in enc]
    rng = np.random.default_rng(0); idx = np.arange(len(clips)); rng.shuffle(idx)
    nv = int(0.25*len(idx)); vs = set(idx[:nv].tolist())
    train = [clips[i] for i in range(len(clips)) if i not in vs]
    val = [clips[i] for i in range(len(clips)) if i in vs]
    log(f"train {len(train)} val {len(val)}")

    casc = default_cascade(SR)
    conds = {"clean": lambda w: w, "noise": d_noise, "phone": d_phone}
    val_sets = {c: ([fit(fn(w)) for (w,_) in val], [lab for (_,lab) in val]) for c,fn in conds.items()}

    model = Detector().to(DEV)
    bb = list(model.frontend.ssl.parameters())
    bb_ids = set(id(p) for p in bb)
    head = [p for p in model.parameters() if id(p) not in bb_ids]
    opt = torch.optim.Adam([{"params": bb, "lr": LR}, {"params": head, "lr": HEAD_LR}])
    log(f"bb {sum(p.numel() for p in bb)/1e6:.0f}M@{LR} head {sum(p.numel() for p in head)/1e6:.1f}M@{HEAD_LR}")
    lossf = nn.BCEWithLogitsLoss()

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
        model.train(); rng.shuffle(train); opt.zero_grad(); step=0; lsum=0; nb=0
        for bi in range(0, len(train), BATCH):
            batch = train[bi:bi+BATCH]
            xs = np.stack([fit(casc(w, SR)) for (w,_) in batch])
            y = torch.tensor([lab for (_,lab) in batch], dtype=torch.float32, device=DEV)
            x = torch.from_numpy(xs.astype("float32")).to(DEV)
            loss = lossf(model(x), y) / ACCUM
            loss.backward(); step+=1; lsum+=float(loss)*ACCUM; nb+=1
            if step % ACCUM == 0:
                nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step(); opt.zero_grad()
        m = eval_all(); m["epoch"]=ep; m["loss"]=round(lsum/max(1,nb),4)
        ST["epochs"].append(m); save(); log(f"ep{ep} {m}")

    torch.save({"model": model.state_dict(), "arch": "xlsr_aasist_bce"}, WORK/"finetuned_bce.pt")
    ST["final"]=ST["epochs"][-1] if ST["epochs"] else {}; ST["DF_ARENA_ref"]={"clean":0.0,"noise":0.22,"phone":0.14}
    ST["stage"]="DONE"; save(); log("DONE")


if __name__ == "__main__":
    try: main()
    except Exception as e:
        ST["stage"]="ERROR"; ST["err"]=str(e)[:300]; ST["tb"]=traceback.format_exc()[-1800:]; save(); raise
