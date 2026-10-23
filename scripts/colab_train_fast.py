"""FAST training via cached frozen-SSL features (src/features.py + model_fast.py).
Extract XLS-R (speech) + MERT (music) pooled features ONCE, then train the light
5-output heads for many epochs in seconds. Enables the MERT music branch cheaply.

nohup pattern:  colab exec-upload job.py; console 'HF_TOKEN=.. MUSIC_BACKBONE=m-a-p/MERT-v1-330M nohup python -u job.py &'
Writes /content/dvf/result.json incrementally.
"""
import os, sys, json, time
sys.path.insert(0, "/content")
import numpy as np, torch, soundfile as sf, librosa
from pathlib import Path

DEV = "cuda"; SR = 16000; SEG = 64600
N_SPEECH = int(os.environ.get("N_SPEECH", "200"))
N_MUSIC = int(os.environ.get("N_MUSIC", "150"))
N_MIX = int(os.environ.get("N_MIX", "250"))
EPOCHS = int(os.environ.get("EPOCHS", "40"))
MUSIC_BACKBONE = os.environ.get("MUSIC_BACKBONE", "").strip() or None
WORK = Path("/content/dvf"); WORK.mkdir(parents=True, exist_ok=True)
RESULT = WORK / "result.json"; state = {"stage": "start", "epochs": []}
def save(): RESULT.write_text(json.dumps(state))
def log(m): print(m, flush=True); state["stage"] = m; save()
save()
for d in ("speech", "music"): (WORK / d).mkdir(exist_ok=True)

def _stream(name, cfg, split):
    from datasets import load_dataset
    return load_dataset(name, split=split, streaming=True, trust_remote_code=True) if cfg is None \
        else load_dataset(name, cfg, split=split, streaming=True, trust_remote_code=True)
def grab(sources, n, kind):
    for name, cfg, split in sources:
        try:
            out = []
            for ex in _stream(name, cfg, split):
                a = ex.get("audio");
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
speech = grab([("google/fleurs", "ko_kr", "train"), ("hf-internal-testing/librispeech_asr_dummy", "clean", "validation")], N_SPEECH, "speech")
music = grab([("sanchit-gandhi/gtzan", None, "train"), ("lewtun/music_genres", None, "train")], N_MUSIC, "music")
sp = [str(WORK/"speech"/f"s_{i:05d}.wav") for i in range(len(speech))]
for p, w in zip(sp, speech): sf.write(p, w, SR)
mu = [str(WORK/"music"/f"m_{i:05d}.wav") for i in range(len(music))]
for p, w in zip(mu, music): sf.write(p, w, SR)

from src.data.resynth import EncodecResynth, GriffinLimResynth
from src.data.build_dataset import build
log("building dataset")
gens = {"encodec": EncodecResynth(device=DEV), "griffinlim": GriffinLimResynth(n_iter=12)}
manifest = build(real_voice=sp, real_music=mu, generators=gens, out_dir=str(WORK/"gen"), lang="ko", n_mix=N_MIX if mu else 0)

import pandas as pd
df = pd.read_csv(manifest).reset_index(drop=True)

# ---- real AI music (MusicGen) as a HARD, val-only MUSIC_FAKE holdout ----
N_MUSICGEN = int(os.environ.get("N_MUSICGEN", "40"))
if N_MUSICGEN > 0:
    log("generating musicgen holdout")
    try:
        from src.data.music_gen import MusicGenerator
        (WORK / "musicgen").mkdir(exist_ok=True)
        mg = MusicGenerator(device=DEV, dur_s=4.0)
        clips = mg.generate(N_MUSICGEN, batch=4)
        del mg; torch.cuda.empty_cache()
        rows = [dict(path=str(WORK/"musicgen"/f"mg_{i:05d}.wav"), label=1, has_voice=0, has_music=1,
                     voice_fake="", music_fake=1, source="generated", generator="musicgen",
                     orig_id=f"mg_{i:05d}", lang="none", sr=SR, dur=4.0, codec="", split="", notes="ai_music")
                for i in range(len(clips))]
        for r, w in zip(rows, clips):
            sf.write(r["path"], w, SR)
        df = pd.concat([df, pd.DataFrame(rows)], ignore_index=True)
        log(f"added {len(rows)} musicgen (val-only holdout)")
    except Exception as e:
        state["musicgen_error"] = str(e)[:120]; save(); log(f"musicgen skipped: {str(e)[:60]}")
        torch.cuda.empty_cache()
log(f"rows {len(df)} | generators {sorted(df['generator'].unique())}")

# ---- load all clips + extract features ONCE (heterogeneous speech backbones) ----
from src.features import cache_features
from src.dataset import load_audio
SPEECH_BACKBONES = [b for b in os.environ.get(
    "SPEECH_BACKBONES", "facebook/wav2vec2-xls-r-300m,microsoft/wavlm-base-plus").split(",") if b.strip()]
log("loading clips")
wavs = [load_audio(p) for p in df["path"]]
sp_feats = []
for bb in SPEECH_BACKBONES:
    log(f"extracting {bb} features")
    try:
        sp_feats.append(torch.from_numpy(cache_features(bb, wavs, DEV, 16000)).to(DEV))
    except Exception as e:
        log(f"{bb} failed: {str(e)[:60]}")
mu_feat = None
if MUSIC_BACKBONE:
    try:
        log(f"extracting {MUSIC_BACKBONE} features")
        mu_feat = torch.from_numpy(cache_features(MUSIC_BACKBONE, wavs, DEV, 24000)).to(DEV)
    except Exception as e:
        state["music_feat_error"] = str(e)[:120]; save(); log(f"music feat failed: {str(e)[:60]}")
state["speech_backbones"] = SPEECH_BACKBONES; save()
log(f"features: speech {[tuple(f.shape) for f in sp_feats]} music {tuple(mu_feat.shape) if mu_feat is not None else None}")

# ---- targets + LOO split (griffinlim held out) ----
def col(name, default=0):
    return pd.to_numeric(df[name], errors="coerce").fillna(default).to_numpy()
file_fake = torch.tensor(col("label"), dtype=torch.long, device=DEV)
has_v = col("has_voice"); has_m = col("has_music")
vfake = torch.tensor(col("voice_fake"), dtype=torch.long, device=DEV)
mfake = torch.tensor(col("music_fake"), dtype=torch.long, device=DEV)
vpres = torch.tensor(has_v, dtype=torch.long, device=DEV); mpres = torch.tensor(has_m, dtype=torch.long, device=DEV)
vmask = torch.tensor((has_v == 1) & df["voice_fake"].notna().to_numpy(), device=DEV)
mmask = torch.tensor((has_m == 1) & df["music_fake"].notna().to_numpy(), device=DEV)

rng = np.random.default_rng(0)
# hold out griffinlim (general unseen). Real AI music (musicgen) is now split train/val:
# ~30% held out so we both TRAIN on real AI music and TEST music detection on it.
is_hold = ((df["label"] == 1) & (df["generator"] == "griffinlim")).to_numpy()
real_idx = np.where(df["label"].to_numpy() == 0)[0]
val_real = rng.choice(real_idx, size=max(1, int(0.3 * len(real_idx))), replace=False)
mg_idx = np.where((df["generator"] == "musicgen").to_numpy())[0]
mg_val = rng.choice(mg_idx, size=max(1, int(0.3 * len(mg_idx))), replace=False) if len(mg_idx) else np.array([], int)
val_mask = is_hold.copy(); val_mask[val_real] = True; val_mask[mg_val] = True
tr_i = torch.tensor(np.where(~val_mask)[0], device=DEV); va_i = torch.tensor(np.where(val_mask)[0], device=DEV)
log(f"train {len(tr_i)} | val {len(va_i)}")

from src.model_fast import FastMultiTask
from src.train import component_metrics, summarize
speech_specs = [(f.shape[1], f.shape[2]) for f in sp_feats]
music_spec = (mu_feat.shape[1], mu_feat.shape[2]) if mu_feat is not None else None
model = FastMultiTask(speech_specs=speech_specs, hid=256, music_spec=music_spec, dropout=0.3).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=5e-4)

def batch_targets(idx):
    return {"file_fake": file_fake[idx], "voice_fake": vfake[idx], "music_fake": mfake[idx],
            "voice_fake_mask": vmask[idx], "music_fake_mask": mmask[idx],
            "voice_present": vpres[idx], "music_present": mpres[idx]}

def sp_idx(idx):
    return [f[idx] for f in sp_feats]

def evaluate_fast():
    model.eval()
    with torch.no_grad():
        o = model.predict(sp_idx(va_i), mu_feat[va_i] if mu_feat is not None else None)
    P = {k: o[k].cpu().numpy() for k in o}
    L = {"file_fake": file_fake[va_i].cpu().numpy(), "voice_fake": vfake[va_i].cpu().numpy(),
         "music_fake": mfake[va_i].cpu().numpy(), "voice_present": vpres[va_i].cpu().numpy(),
         "music_present": mpres[va_i].cpu().numpy()}
    M = {"voice_fake": vmask[va_i].cpu().numpy().astype(bool), "music_fake": mmask[va_i].cpu().numpy().astype(bool)}
    m = component_metrics(P, L, M); m.update(summarize(m)); return m

log("training (fast heads on cached features)")
bs = 64
t0 = time.time()
for ep in range(EPOCHS):
    model.train()
    perm = tr_i[torch.randperm(len(tr_i), device=DEV)]
    for i in range(0, len(perm), bs):
        idx = perm[i:i + bs]
        loss = model(sp_idx(idx), mu_feat[idx] if mu_feat is not None else None, batch_targets(idx))["loss"]
        opt.zero_grad(); loss.backward(); opt.step()
    if ep % 4 == 0 or ep == EPOCHS - 1:
        m = evaluate_fast(); rec = {k: round(float(v), 4) for k, v in m.items()}; rec["epoch"] = ep
        state["epochs"].append(rec); save()
        print(f"ep{ep} FILE {rec['FILE_EER']} VOICE {rec['VOICE_EER']} MUSIC {rec['MUSIC_EER']} "
              f"VP {rec['VOICE_PRESENT_AUC']} MP {rec['MUSIC_PRESENT_AUC']} final~{rec['final_est']}", flush=True)
state["train_sec"] = round(time.time() - t0)
# save trained heads for the submission package
torch.save({"model": model.state_dict(), "speech_specs": speech_specs, "music_spec": music_spec,
            "hid": 256, "speech_backbones": SPEECH_BACKBONES, "music_backbone": MUSIC_BACKBONE,
            "metrics": state["epochs"][-1] if state["epochs"] else {}}, WORK / "heads.pt")
print(f"saved heads.pt -> /content/dvf/heads.pt", flush=True)

# ---- assemble submit.zip (offline package) ----
if os.environ.get("PACKAGE") == "1":
    log("packaging submit.zip")
    import shutil, subprocess
    from huggingface_hub import snapshot_download
    S = Path("/content/submit")
    (S / "model").mkdir(parents=True, exist_ok=True)
    (S / "data" / "test").mkdir(parents=True, exist_ok=True)
    (S / "output").mkdir(exist_ok=True)
    names = {"facebook/wav2vec2-xls-r-300m": "xls-r-300m", "microsoft/wavlm-base-plus": "wavlm-base-plus"}
    for bb in SPEECH_BACKBONES:
        snapshot_download(bb, local_dir=str(S / "model" / names.get(bb, bb.split("/")[-1])))
    if MUSIC_BACKBONE:
        snapshot_download(MUSIC_BACKBONE, local_dir=str(S / "model" / "mert-v1-330m"))
    shutil.copytree("/content/src", S / "src", dirs_exist_ok=True)
    shutil.copy("/content/submit_script.py", S / "script.py")
    shutil.copy(WORK / "heads.pt", S / "model" / "heads.pt")
    shutil.copy("/content/subdata/sample_submission.csv", S / "data" / "sample_submission.csv")
    for f in Path("/content/subdata/test").glob("*"):
        shutil.copy(f, S / "data" / "test" / f.name)
    (S / "requirements.txt").write_text("nnAudio\n")
    log("offline test of submit/script.py on dummy")
    env = {**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    rc = subprocess.run([sys.executable, "script.py"], cwd=str(S), env=env,
                        capture_output=True, text=True)
    state["submit_test_stdout"] = (rc.stdout or "")[-300:]
    state["submit_test_stderr"] = (rc.stderr or "")[-400:]; save()
    print("SUBMIT TEST rc", rc.returncode, rc.stdout[-200:], rc.stderr[-300:], flush=True)
    if rc.returncode == 0:
        subprocess.run(["zip", "-r", "-q", "/content/submit.zip", "."], cwd=str(S))
        sz = os.path.getsize("/content/submit.zip") / 1e9
        state["submit_zip_gb"] = round(sz, 2); save()
        log(f"submit.zip ready {sz:.2f} GB")
    else:
        log("submit test FAILED — see submit_test_stderr")

state["stage"] = "done"; save()
print(f"FAST DONE in {state['train_sec']}s (train only)", flush=True)
