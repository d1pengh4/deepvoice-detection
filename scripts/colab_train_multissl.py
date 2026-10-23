"""Multi-SSL ensemble training (Dacon 236749) — L4, frozen-feature cache.

Heterogeneous speech front-end (XLS-R + WavLM + ECAPA-TDNN) fused by CONCAT, plus the
MERT music tower, trained as light 5-output heads on cached features (seconds/epoch).
Hard augmentation is injected at *cache time* (label-preserving, symmetric on real/fake)
by adding augmented copies of the TRAIN clips — this keeps the feature-cache speed while
giving the RawBoost/codec/noise/band-limit robustness the leaderboard needs.

Run (nohup pattern):
  colab new -s ssl-ensemble --gpu L4
  colab upload -s ssl-ensemble /tmp/src.tgz + this file
  console: HF_TOKEN=.. HF_HUB_DISABLE_XET=1 nohup python -u colab_train_multissl.py &
  # poll /content/dvf_ms/result.json ; download multissl_best.pt
Env knobs mirror configs/multissl.yaml. Writes result.json incrementally.
"""
import os, sys, json, time
sys.path.insert(0, "/content")
import numpy as np, torch, soundfile as sf, librosa
from pathlib import Path

DEV = "cuda"; SR = 16000; SEG = 64600
N_SPEECH = int(os.environ.get("N_SPEECH", "400"))
N_MUSIC = int(os.environ.get("N_MUSIC", "200"))
N_MIX = int(os.environ.get("N_MIX", "300"))
N_MUSICGEN = int(os.environ.get("N_MUSICGEN", "100"))
EPOCHS = int(os.environ.get("EPOCHS", "40"))
AUG_COPIES = int(os.environ.get("AUG_COPIES", "1"))   # hard-augmented copies per TRAIN clip
FUSION = os.environ.get("FUSION", "concat")
HID = int(os.environ.get("HID", "256"))
SPEECH_BACKBONES = [b for b in os.environ.get(
    "SPEECH_BACKBONES",
    "facebook/wav2vec2-xls-r-300m,microsoft/wavlm-base-plus,speechbrain/spkrec-ecapa-voxceleb"
).split(",") if b.strip()]
MUSIC_BACKBONE = os.environ.get("MUSIC_BACKBONE", "m-a-p/MERT-v1-330M").strip() or None

WORK = Path("/content/dvf_ms"); WORK.mkdir(parents=True, exist_ok=True)
RESULT = WORK / "result.json"; state = {"stage": "start", "epochs": [], "backbones": SPEECH_BACKBONES}
def save(): RESULT.write_text(json.dumps(state))
def log(m): print(m, flush=True); state["stage"] = m; save()
save()
for d in ("speech", "music", "aug"): (WORK / d).mkdir(exist_ok=True)

# -- corpora (streaming) ----------------------------------------------------- #
def _stream(name, cfg, split):
    from datasets import load_dataset
    return load_dataset(name, split=split, streaming=True, trust_remote_code=True) if cfg is None \
        else load_dataset(name, cfg, split=split, streaming=True, trust_remote_code=True)
def grab(sources, n, kind):
    for name, cfg, split in sources:
        try:
            out = []
            for ex in _stream(name, cfg, split):
                a = ex.get("audio")
                if a is None: continue
                w = np.asarray(a["array"], dtype=np.float32)
                if w.ndim > 1: w = w.mean(-1)
                if a["sampling_rate"] != SR: w = librosa.resample(w, orig_sr=a["sampling_rate"], target_sr=SR)
                if len(w) < SR * 1.5: continue
                out.append(w[: SR * 4])
                if len(out) >= n: break
            if out: log(f"{kind}: {name} -> {len(out)}"); return out
        except Exception as e: log(f"{kind} {name} failed: {str(e)[:50]}")
    return []

log("loading corpora")
speech = grab([("google/fleurs", "ko_kr", "train"),
               ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation")], N_SPEECH, "speech")
music = grab([("sanchit-gandhi/gtzan", None, "train"), ("lewtun/music_genres", None, "train")], N_MUSIC, "music")
sp = [str(WORK/"speech"/f"s_{i:05d}.wav") for i in range(len(speech))]
for p, w in zip(sp, speech): sf.write(p, w, SR)
mu = [str(WORK/"music"/f"m_{i:05d}.wav") for i in range(len(music))]
for p, w in zip(mu, music): sf.write(p, w, SR)

from src.data.resynth import EncodecResynth, GriffinLimResynth
from src.data.build_dataset import build
log("building dataset (matched resynth pairs + program mix)")
gens = {"encodec": EncodecResynth(device=DEV), "griffinlim": GriffinLimResynth(n_iter=12)}
manifest = build(real_voice=sp, real_music=mu, generators=gens, out_dir=str(WORK/"gen"),
                 lang="ko", n_mix=N_MIX if mu else 0)

import pandas as pd
df = pd.read_csv(manifest).reset_index(drop=True)

# real AI music (MusicGen) — genuine unseen music, split train/val
if N_MUSICGEN > 0:
    log("generating musicgen")
    try:
        from src.data.music_gen import MusicGenerator
        (WORK / "musicgen").mkdir(exist_ok=True)
        mg = MusicGenerator(device=DEV, dur_s=4.0)
        clips = mg.generate(N_MUSICGEN, batch=4); del mg; torch.cuda.empty_cache()
        rows = [dict(path=str(WORK/"musicgen"/f"mg_{i:05d}.wav"), label=1, has_voice=0, has_music=1,
                     voice_fake="", music_fake=1, source="generated", generator="musicgen",
                     orig_id=f"mg_{i:05d}", lang="none", sr=SR, dur=4.0, codec="", split="", notes="ai_music")
                for i in range(len(clips))]
        for r, w in zip(rows, clips): sf.write(r["path"], w, SR)
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
        log(f"added {len(rows)} musicgen")
    except Exception as e:
        state["musicgen_error"] = str(e)[:120]; save(); torch.cuda.empty_cache()
        log(f"musicgen skipped: {str(e)[:60]}")
log(f"rows {len(df)} | generators {sorted(df['generator'].unique())}")

# -- LOO split BEFORE augmentation (griffinlim + 30% real + 30% musicgen held out) -- #
from src.dataset import load_audio
rng = np.random.default_rng(0)
is_hold = ((df["label"] == 1) & (df["generator"] == "griffinlim")).to_numpy()
real_idx = np.where(df["label"].to_numpy() == 0)[0]
val_real = rng.choice(real_idx, size=max(1, int(0.3 * len(real_idx))), replace=False)
mg_idx = np.where((df["generator"] == "musicgen").to_numpy())[0]
mg_val = rng.choice(mg_idx, size=max(1, int(0.3 * len(mg_idx))), replace=False) if len(mg_idx) else np.array([], int)
val_mask = is_hold.copy(); val_mask[val_real] = True; val_mask[mg_val] = True
df["is_val"] = val_mask

# -- hard augmentation: add label-preserving copies of TRAIN clips (symmetric real/fake) -- #
from src.augment import hard_cascade
log(f"loading clips + hard augmentation (AUG_COPIES={AUG_COPIES})")
base_wavs = [load_audio(p) for p in df["path"]]        # aligned with df rows
casc = hard_cascade(SR, rir_dir=os.environ.get("RIR_DIR"), noise_dir=os.environ.get("NOISE_DIR"))
wavs = list(base_wavs)
aug_rows = []
if AUG_COPIES > 0:
    train_pos = np.where(~val_mask)[0]
    for c in range(AUG_COPIES):
        for j in train_pos:
            try:
                w = casc(base_wavs[j].astype(np.float32), SR)
            except Exception:
                w = base_wavs[j]
            wavs.append(np.asarray(w, dtype=np.float32))
            r = df.iloc[j].to_dict(); r["is_val"] = False; r["notes"] = f"aug{c}"; aug_rows.append(r)
    if aug_rows:
        df = pd.concat([df, pd.DataFrame(aug_rows)], ignore_index=True)
    log(f"after aug: rows {len(df)} (added {len(aug_rows)} augmented train clips)")
assert len(wavs) == len(df), (len(wavs), len(df))

# -- cache all backbones ONCE (XLS-R + WavLM + ECAPA speech, MERT music) -- #
from src.features_multissl import cache_all
sp_np, mu_np, specs = cache_all(SPEECH_BACKBONES, MUSIC_BACKBONE, wavs, DEV, batch=16, seg=SEG, log=log)
state["feature_specs"] = specs; save()
if not sp_np:
    log("FATAL: no speech backbone produced features"); state["stage"] = "failed"; save(); sys.exit(1)
sp_feats = [torch.from_numpy(f).to(DEV) for f in sp_np]
mu_feat = torch.from_numpy(mu_np).to(DEV) if mu_np is not None else None
log(f"features: speech {[tuple(f.shape) for f in sp_feats]} music {tuple(mu_feat.shape) if mu_feat is not None else None}")

# -- targets -- #
def col(name, default=0):
    return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy()
file_fake = torch.tensor(col("label"), dtype=torch.long, device=DEV)
has_v = col("has_voice"); has_m = col("has_music")
vfake = torch.tensor(col("voice_fake"), dtype=torch.long, device=DEV)
mfake = torch.tensor(col("music_fake"), dtype=torch.long, device=DEV)
vpres = torch.tensor(has_v, dtype=torch.long, device=DEV); mpres = torch.tensor(has_m, dtype=torch.long, device=DEV)
vmask = torch.tensor((has_v == 1) & df["voice_fake"].notna().to_numpy(), device=DEV)
mmask = torch.tensor((has_m == 1) & df["music_fake"].notna().to_numpy(), device=DEV)
val_mask = df["is_val"].to_numpy().astype(bool)
tr_i = torch.tensor(np.where(~val_mask)[0], device=DEV); va_i = torch.tensor(np.where(val_mask)[0], device=DEV)
log(f"train {len(tr_i)} | val {len(va_i)}")

# -- model / optim -- #
from src.model_multissl import MultiSSLMultiTask
from src.train import component_metrics, summarize
speech_specs = specs["speech_specs"]; music_spec = specs["music_spec"]
model = MultiSSLMultiTask(speech_specs=speech_specs, hid=HID, music_spec=music_spec,
                          fusion=FUSION, dropout=0.3).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)
state["n_params_K"] = sum(p.numel() for p in model.parameters()) // 1000; save()

def batch_targets(idx):
    return {"file_fake": file_fake[idx], "voice_fake": vfake[idx], "music_fake": mfake[idx],
            "voice_fake_mask": vmask[idx], "music_fake_mask": mmask[idx],
            "voice_present": vpres[idx], "music_present": mpres[idx]}
def sp_idx(idx): return [f[idx] for f in sp_feats]

def evaluate():
    model.eval()
    with torch.no_grad():
        o = model.predict(sp_idx(va_i), mu_feat[va_i] if mu_feat is not None else None)
    P = {k: o[k].cpu().numpy() for k in o}
    L = {"file_fake": file_fake[va_i].cpu().numpy(), "voice_fake": vfake[va_i].cpu().numpy(),
         "music_fake": mfake[va_i].cpu().numpy(), "voice_present": vpres[va_i].cpu().numpy(),
         "music_present": mpres[va_i].cpu().numpy()}
    M = {"voice_fake": vmask[va_i].cpu().numpy().astype(bool), "music_fake": mmask[va_i].cpu().numpy().astype(bool)}
    m = component_metrics(P, L, M); m.update(summarize(m)); return m

log(f"training MultiSSL[{FUSION}] on cached features")
bs = int(os.environ.get("BS", "64")); t0 = time.time(); best = 1e9
for ep in range(EPOCHS):
    model.train()
    perm = tr_i[torch.randperm(len(tr_i), device=DEV)]
    for i in range(0, len(perm), bs):
        idx = perm[i:i + bs]
        loss = model(sp_idx(idx), mu_feat[idx] if mu_feat is not None else None, batch_targets(idx))["loss"]
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0); opt.step()
    if ep % 4 == 0 or ep == EPOCHS - 1:
        m = evaluate(); rec = {k: round(float(v), 4) for k, v in m.items()}; rec["epoch"] = ep
        state["epochs"].append(rec); save()
        weer = 0.45*m["FILE_EER"] + 0.27*m["MUSIC_EER"] + 0.18*m["VOICE_EER"]
        if weer < best:
            best = weer
            torch.save({"model": model.state_dict(), "speech_specs": speech_specs, "music_spec": music_spec,
                        "hid": HID, "fusion": FUSION, "speech_backbones": specs["speech_backbones"],
                        "music_backbone": MUSIC_BACKBONE, "metrics": rec}, WORK / "multissl_best.pt")
            state["best_epoch"] = ep; state["best_weer"] = round(best, 4); save()
        print(f"ep{ep} FILE {rec['FILE_EER']} VOICE {rec['VOICE_EER']} MUSIC {rec['MUSIC_EER']} "
              f"VP {rec['VOICE_PRESENT_AUC']} MP {rec['MUSIC_PRESENT_AUC']} wEER~{weer:.4f} final~{rec['final_est']}",
              flush=True)
state["train_sec"] = round(time.time() - t0); state["stage"] = "done"; save()
print(f"MULTISSL DONE in {state['train_sec']}s | best wEER {best:.4f} @ep{state.get('best_epoch')} "
      f"-> /content/dvf_ms/multissl_best.pt (download to models_robust/multissl_best.pt)", flush=True)
