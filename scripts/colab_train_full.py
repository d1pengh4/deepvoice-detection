"""Full 5-output run on Colab: speech + music + resynth fakes + programmatic mixing,
then train and report ALL components (FILE/VOICE/MUSIC EER + presence AUC) on the
unseen (leave-one-generator-out) split. First run that exercises the music (27%) and
presence (10%) axes end-to-end.

Run in a persistent session after uploading src:  colab exec -s dv -f scripts/colab_train_full.py
"""
import os, sys, time
sys.path.insert(0, "/content")
import numpy as np, torch, soundfile as sf, librosa
from pathlib import Path

DEV = "cuda"; SR = 16000
N_SPEECH = int(os.environ.get("N_SPEECH", "160"))
N_MUSIC = int(os.environ.get("N_MUSIC", "120"))
N_MIX = int(os.environ.get("N_MIX", "220"))
EPOCHS = int(os.environ.get("EPOCHS", "5"))
CLIP_S = 4
WORK = Path("/content/dvf"); (WORK / "speech").mkdir(parents=True, exist_ok=True); (WORK / "music").mkdir(parents=True, exist_ok=True)


def _stream(name, cfg, split):
    from datasets import load_dataset
    if cfg is None:
        return load_dataset(name, split=split, streaming=True, trust_remote_code=True)
    return load_dataset(name, cfg, split=split, streaming=True, trust_remote_code=True)


def grab(sources, n, kind):
    for name, cfg, split in sources:
        try:
            ds = _stream(name, cfg, split); out = []
            for ex in ds:
                a = ex.get("audio")
                if a is None:
                    continue
                w = np.asarray(a["array"], dtype=np.float32)
                if w.ndim > 1:
                    w = w.mean(-1)
                if a["sampling_rate"] != SR:
                    w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
                if len(w) < SR * 1.5:
                    continue
                out.append(w[: SR * CLIP_S])
                if len(out) >= n:
                    break
            if out:
                print(f"{kind}: {name} -> {len(out)} clips", flush=True); return out
        except Exception as e:
            print(f"{kind} {name} failed: {str(e)[:70]}", flush=True)
    return []

speech = grab([("google/fleurs", "ko_kr", "train"), ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation")], N_SPEECH, "speech")
music = grab([("marsyas/gtzan", None, "train"), ("lewtun/music_genres", None, "train")], N_MUSIC, "music")

sp = []
for i, w in enumerate(speech):
    p = WORK / "speech" / f"s_{i:05d}.wav"; sf.write(p, w, SR); sp.append(str(p))
mu = []
for i, w in enumerate(music):
    p = WORK / "music" / f"m_{i:05d}.wav"; sf.write(p, w, SR); mu.append(str(p))
print(f"saved speech {len(sp)} music {len(mu)}", flush=True)

# ---- build matched-pair + mixed dataset ----
from src.data.resynth import EncodecResynth, GriffinLimResynth
from src.data.build_dataset import build
t0 = time.time()
gens = {"encodec": EncodecResynth(device=DEV), "griffinlim": GriffinLimResynth(n_iter=12)}
manifest = build(real_voice=sp, real_music=mu, generators=gens, out_dir=str(WORK / "gen"),
                 lang="ko", n_mix=N_MIX if mu else 0)
print(f"dataset built in {time.time()-t0:.0f}s", flush=True)

import pandas as pd
df = pd.read_csv(manifest)
print("rows", len(df), "| has_music sum", int(df["has_music"].sum()), "| label counts", df["label"].value_counts().to_dict(), flush=True)

# ---- train 5-output, unseen = leave-out griffinlim ----
from src.dataset import DeepvoiceDataset, collate, split_leave_one_generator
from src.model import DeepvoiceMultiTask
from src.train import evaluate
from torch.utils.data import DataLoader

train_df, val_df = split_leave_one_generator(manifest, "griffinlim")
print(f"train {len(train_df)} | val {len(val_df)}", flush=True)
tr = DeepvoiceDataset(train_df, augment=None, dur_s=4.0, train=True)
va = DeepvoiceDataset(val_df, augment=None, dur_s=4.0, train=False)
trl = DataLoader(tr, batch_size=16, shuffle=True, num_workers=2, collate_fn=collate, drop_last=True)
val = DataLoader(va, batch_size=16, shuffle=False, num_workers=2, collate_fn=collate)

model = DeepvoiceMultiTask(hf_id="facebook/wav2vec2-xls-r-300m", dim=256, freeze_ssl=True).to(DEV)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
print(f"trainable params: {sum(p.numel() for p in params)/1e6:.1f}M", flush=True)

for ep in range(EPOCHS):
    model.train(); t1 = time.time()
    for wav, tgt in trl:
        wav = wav.to(DEV); tgt = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in tgt.items()}
        loss = model(wav, tgt)["loss"]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
    m = evaluate(model, val, DEV)
    print(f"ep{ep} {time.time()-t1:.0f}s | FILE-EER {m['FILE_EER']:.3f} VOICE-EER {m['VOICE_EER']:.3f} "
          f"MUSIC-EER {m['MUSIC_EER']:.3f} | VP-AUC {m['VOICE_PRESENT_AUC']:.3f} MP-AUC {m['MUSIC_PRESENT_AUC']:.3f} "
          f"| final~{m['final_est']:.4f}", flush=True)
print("FULL TRAIN DONE", flush=True)
