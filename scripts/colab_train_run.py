"""First real end-to-end run on Colab: build a small matched-pair dataset from a real
speech corpus, train the 5-output model (frozen XLS-R-300M), and report the **unseen**
(leave-one-generator-out) metrics — our first measured baseline.

Expects our repo at /content (src uploaded). Run in a persistent session after upload:
  colab exec -s dv -f scripts/colab_train_run.py
"""
import os, sys, time
sys.path.insert(0, "/content")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

import numpy as np, torch, soundfile as sf
from pathlib import Path

DEV = "cuda"
SR = 16000
N_CLIPS = int(os.environ.get("N_CLIPS", "250"))
EPOCHS = int(os.environ.get("EPOCHS", "5"))
WORK = Path("/content/dv"); WORK.mkdir(exist_ok=True)
SRC = WORK / "real_src"; SRC.mkdir(exist_ok=True)

# ---------- 1. real speech corpus (Korean preferred; robust fallbacks) ----------
def load_corpus(n):
    from datasets import load_dataset
    tries = [
        ("google/fleurs", "ko_kr", "train", "ko"),          # public Korean speech
        ("kresnik/zeroth_korean", None, "train", "ko"),
        ("google/fleurs", "en_us", "train", "en"),
        ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation", "en"),
    ]
    for name, cfg, split, lang in tries:
        try:
            if cfg is None:
                ds = load_dataset(name, split=split, streaming=True, trust_remote_code=True)
            else:
                ds = load_dataset(name, cfg, split=split, streaming=True, trust_remote_code=True)
            out = []
            for ex in ds:
                a = ex["audio"]
                w = np.asarray(a["array"], dtype=np.float32)
                if a["sampling_rate"] != SR:
                    import librosa; w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
                if len(w) < SR * 1.5:  # skip <1.5s
                    continue
                out.append(w[: SR * 5])  # trim to 5s (bounds Griffin-Lim CPU cost)
                if len(out) >= n:
                    break
            if out:
                print(f"corpus: {name} ({lang}) -> {len(out)} clips")
                return out, lang
        except Exception as e:
            print(f"corpus {name} failed: {str(e)[:80]}")
    raise RuntimeError("no corpus available")

clips, lang = load_corpus(N_CLIPS)
real_paths = []
for i, w in enumerate(clips):
    p = SRC / f"v_{i:05d}.wav"; sf.write(p, w, SR); real_paths.append(str(p))

# ---------- 2. build matched-pair dataset (2 generator families for LOO) ----------
from src.data.resynth import EncodecResynth, GriffinLimResynth
from src.data.build_dataset import build

t0 = time.time()
gens = {"encodec": EncodecResynth(device=DEV), "griffinlim": GriffinLimResynth(n_iter=16)}
manifest = build(real_voice=real_paths, real_music=None, generators=gens,
                 out_dir=str(WORK / "gen"), lang=lang, n_mix=0)
print(f"dataset built in {time.time()-t0:.0f}s")

# ---------- 3. train 5-output model, unseen = leave-out 'griffinlim' ----------
from src.dataset import DeepvoiceDataset, collate, split_leave_one_generator
from src.model import DeepvoiceMultiTask
from src.train import evaluate
from torch.utils.data import DataLoader

train_df, val_df = split_leave_one_generator(manifest, "griffinlim")
print(f"train {len(train_df)} | val(unseen griffinlim) {len(val_df)}")
tr = DeepvoiceDataset(train_df, augment=None, dur_s=4.0, train=True)
va = DeepvoiceDataset(val_df, augment=None, dur_s=4.0, train=False)
trl = DataLoader(tr, batch_size=16, shuffle=True, num_workers=2, collate_fn=collate, drop_last=True)
val = DataLoader(va, batch_size=16, shuffle=False, num_workers=2, collate_fn=collate)

t0 = time.time()
model = DeepvoiceMultiTask(hf_id="facebook/wav2vec2-xls-r-300m", dim=256, freeze_ssl=True).to(DEV)
print(f"model loaded in {time.time()-t0:.0f}s")
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)

best = -1
for ep in range(EPOCHS):
    model.train(); t1 = time.time(); run = 0.0
    for step, (wav, tgt) in enumerate(trl):
        wav = wav.to(DEV); tgt = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in tgt.items()}
        out = model(wav, tgt); loss = out["loss"]
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step(); run += float(loss)
    m = evaluate(model, val, DEV)
    print(f"ep{ep} {time.time()-t1:.0f}s loss{run/max(1,len(trl)):.3f} | "
          f"unseen FILE-EER {m['FILE_EER']:.3f} VOICE-EER {m['VOICE_EER']:.3f} final~{m['final_est']:.4f}")
    if m["final_est"] > best:
        best = m["final_est"]
        torch.save({"model": model.state_dict(),
                    "cfg": {"backbone": "facebook/wav2vec2-xls-r-300m", "emb_dim": 256},
                    "metrics": m}, WORK / "best.pt")
print(f"BEST final_est~{best:.4f} | ckpt /content/dv/best.pt")
print("TRAIN RUN DONE")
