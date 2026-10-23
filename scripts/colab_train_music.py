"""Full run WITH real AI-generated music (MusicGen) as MUSIC_FAKE. Robust to the
colab-exec reply timeout: run via nohup on the VM and poll /content/dvf/result.json.

  colab upload -s dv scripts/colab_train_music.py /content/job.py
  echo 'cd /content && HF_TOKEN=... nohup python -u job.py > job.log 2>&1 &' | colab console -s dv
  # then poll: echo 'cat /content/dvf/result.json' | colab console -s dv

Writes per-epoch metrics to /content/dvf/result.json incrementally.
"""
import os, sys, json, time
sys.path.insert(0, "/content")
import numpy as np, torch, soundfile as sf, librosa
from pathlib import Path

DEV = "cuda"; SR = 16000
N_SPEECH = int(os.environ.get("N_SPEECH", "160"))
N_MUSIC = int(os.environ.get("N_MUSIC", "120"))
N_MUSICGEN = int(os.environ.get("N_MUSICGEN", "64"))
N_MIX = int(os.environ.get("N_MIX", "200"))
EPOCHS = int(os.environ.get("EPOCHS", "6"))
CLIP_S = 4
WORK = Path("/content/dvf"); WORK.mkdir(parents=True, exist_ok=True)
RESULT = WORK / "result.json"
state = {"stage": "start", "epochs": []}

def save():
    RESULT.write_text(json.dumps(state, indent=2))

def log(msg):
    print(msg, flush=True); state["stage"] = msg; save()

save()
for d in ("speech", "music", "musicgen"):
    (WORK / d).mkdir(exist_ok=True)

def _stream(name, cfg, split):
    from datasets import load_dataset
    return load_dataset(name, split=split, streaming=True, trust_remote_code=True) if cfg is None \
        else load_dataset(name, cfg, split=split, streaming=True, trust_remote_code=True)

def grab(sources, n, kind):
    for name, cfg, split in sources:
        try:
            ds = _stream(name, cfg, split); out = []
            for ex in ds:
                a = ex.get("audio")
                if a is None: continue
                w = np.asarray(a["array"], dtype=np.float32)
                if w.ndim > 1: w = w.mean(-1)
                if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
                if len(w) < SR * 1.5: continue
                out.append(w[: SR * CLIP_S])
                if len(out) >= n: break
            if out: log(f"{kind}: {name} -> {len(out)}"); return out
        except Exception as e:
            log(f"{kind} {name} failed: {str(e)[:60]}")
    return []

log("loading corpora")
speech = grab([("google/fleurs", "ko_kr", "train"), ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation")], N_SPEECH, "speech")
music = grab([("marsyas/gtzan", None, "train"), ("lewtun/music_genres", None, "train")], N_MUSIC, "music")
sp = [str((WORK/"speech"/f"s_{i:05d}.wav")) for i in range(len(speech))]
for p, w in zip(sp, speech): sf.write(p, w, SR)
mu = [str((WORK/"music"/f"m_{i:05d}.wav")) for i in range(len(music))]
for p, w in zip(mu, music): sf.write(p, w, SR)

# ---- resynth matched-pair + mixed dataset ----
from src.data.resynth import EncodecResynth, GriffinLimResynth
from src.data.build_dataset import build
log("building resynth dataset")
gens = {"encodec": EncodecResynth(device=DEV), "griffinlim": GriffinLimResynth(n_iter=12)}
manifest = build(real_voice=sp, real_music=mu, generators=gens, out_dir=str(WORK/"gen"),
                 lang="ko", n_mix=N_MIX if mu else 0)

import pandas as pd, csv as _csv
df = pd.read_csv(manifest)

# ---- real AI music (MusicGen) as MUSIC_FAKE — robust: never kills the run ----
if N_MUSICGEN > 0:
    log("generating AI music (musicgen)")
    try:
        from src.data.music_gen import MusicGenerator
        mg = MusicGenerator(device=DEV, dur_s=CLIP_S)
        clips = mg.generate(N_MUSICGEN, batch=4)  # small batch to avoid T4 OOM
        del mg; torch.cuda.empty_cache()
        rows = []
        for i, w in enumerate(clips):
            p = WORK/"musicgen"/f"mg_{i:05d}.wav"; sf.write(p, w, SR)
            rows.append(dict(path=str(p), label=1, has_voice=0, has_music=1, voice_fake="", music_fake=1,
                             source="generated", generator="musicgen", orig_id=f"mg_{i:05d}", lang="none",
                             sr=SR, dur=round(len(w)/SR,2), codec="", split="", notes="ai_music"))
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
        df.to_csv(manifest, index=False)
        log(f"added {len(rows)} musicgen clips")
    except Exception as e:
        state["musicgen_error"] = str(e)[:120]; save()
        log(f"musicgen skipped: {str(e)[:80]}")
        torch.cuda.empty_cache()

log(f"dataset rows {len(df)} | music_fake rows {int((df['music_fake']==1).sum())} | generators {sorted(df['generator'].unique())}")

# ---- train 5-output, unseen = leave-out griffinlim ----
from src.dataset import DeepvoiceDataset, collate, split_leave_one_generator
from src.model import DeepvoiceMultiTask
from src.train import evaluate
from torch.utils.data import DataLoader

train_df, val_df = split_leave_one_generator(manifest, "griffinlim")
log(f"train {len(train_df)} | val {len(val_df)}")
tr = DeepvoiceDataset(train_df, augment=None, dur_s=4.0, train=True)
va = DeepvoiceDataset(val_df, augment=None, dur_s=4.0, train=False)
trl = DataLoader(tr, batch_size=16, shuffle=True, num_workers=2, collate_fn=collate, drop_last=True)
val = DataLoader(va, batch_size=16, shuffle=False, num_workers=2, collate_fn=collate)

MUSIC_BACKBONE = os.environ.get("MUSIC_BACKBONE", "").strip() or None
try:
    model = DeepvoiceMultiTask(hf_id="facebook/wav2vec2-xls-r-300m", dim=256, freeze_ssl=True,
                               music_hf_id=MUSIC_BACKBONE, music_dim=256, music_sr=24000).to(DEV)
    log(f"model built (music_branch={MUSIC_BACKBONE})")
except Exception as e:
    state["music_branch_error"] = str(e)[:120]; save()
    log(f"music branch failed ({str(e)[:60]}) -> fallback shared")
    model = DeepvoiceMultiTask(hf_id="facebook/wav2vec2-xls-r-300m", dim=256, freeze_ssl=True).to(DEV)
params = [p for p in model.parameters() if p.requires_grad]
opt = torch.optim.AdamW(params, lr=1e-4, weight_decay=1e-4)
log("training")
for ep in range(EPOCHS):
    model.train(); t1 = time.time()
    for wav, tgt in trl:
        wav = wav.to(DEV); tgt = {k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in tgt.items()}
        loss = model(wav, tgt)["loss"]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(params, 5.0); opt.step()
    m = evaluate(model, val, DEV)
    rec = {k: round(float(v), 4) for k, v in m.items()}
    rec["epoch"] = ep; rec["sec"] = round(time.time()-t1)
    state["epochs"].append(rec); save()
    print(f"ep{ep} FILE {rec['FILE_EER']} VOICE {rec['VOICE_EER']} MUSIC {rec['MUSIC_EER']} "
          f"VP {rec['VOICE_PRESENT_AUC']} MP {rec['MUSIC_PRESENT_AUC']} final~{rec['final_est']}", flush=True)
state["stage"] = "done"; save()
print("TRAIN MUSIC DONE", flush=True)
