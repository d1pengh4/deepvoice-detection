#!/usr/bin/env python3
"""음성-혼합 FILE 하네스 빌더 (2026-09-09).

핵심: v6full 오프라인 검증은 우리 클립에 음성이 없어 demucs full≈stem → full/stem 차이가
미미해 LB(stem>full)를 예측 못 했다. 여기서는 real 음성을 실제로 섞어 full-mix를 오염시켜
stem(분리 반주)의 강건성을 드러낸다. 고정 v4 MERT head를 적용해 배포와 동일 점수를 낸다.

출력: harness_scores.npz(labels, voice_mixed, gen, mert_full/stem, sonics_full/stem).
로컬 스코어러가 voice_mixed==1에서 stem-우세 vs full-우세 music-EER을 비교 → 신뢰 게이트.

ASSETS(/content/music_diag_assets): htdemucs/, sonics/, sonics_pkg/, vendor/, mert/{music_head_fp16.pt,specs.json}
MERT 백본은 HF에서 다운로드(ungated). 온라인 실행(오프라인 플래그 설정 안 함).
"""
import os, sys, json, csv, subprocess
from pathlib import Path
import numpy as np

BASE = Path("/content") if Path("/content").exists() else Path(__file__).resolve().parent.parent
ASSETS = BASE / "music_diag_assets"
OUT = Path(os.environ.get("OUT_DIR", str(BASE / "voice_harness_out")))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
MANIFEST = BASE / "data" / "manifest_music_v2.csv"
FAKE_GENS = {"musicgen", "audioldm1", "audioldm2", "stableaudio", "encodec_music"}
SEG = 64_600; SONICS_SEG = 80_000; SEED = 0
N_PER_FAM = int(os.environ.get("N_PER_FAM", "50"))
N_REAL = int(os.environ.get("N_REAL", "150"))
N_VOICE = int(os.environ.get("N_VOICE", "150"))
CACHE = OUT / "cache"; CACHE.mkdir(exist_ok=True)  # resumable demucs

state = {"stage": "start"}
def save():
    tmp = RESULT.with_suffix(".tmp"); tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False)); tmp.replace(RESULT)
def log(m): print(f"[harness] {m}", flush=True)
save()
def fatal(k, e, tb):
    import traceback
    state.update(stage='fatal', error=''.join(traceback.format_exception(k, e, tb))[-1000:]); save(); sys.__excepthook__(k, e, tb)
sys.excepthook = fatal

try:
    import demucs  # noqa
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "demucs==4.0.1"])
import librosa, soundfile as sf, torch, torchaudio
import torch.nn as nn
from demucs.apply import apply_model
from demucs.pretrained import get_model
from demucs.separate import load_track
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)

# ---- 1. real voice (online) ----
state["stage"] = "fetch_voice"; save()
voice_wavs = []
def _collect(ds):
    for ex in ds:
        a = ex["audio"]; w = np.asarray(a["array"], dtype=np.float32); srr = a["sampling_rate"]
        if srr != 16000: w = librosa.resample(w, orig_sr=srr, target_sr=16000)
        if w.size >= 16000 and float(np.max(np.abs(w))) > 1e-3: voice_wavs.append(w.astype(np.float32))
try:
    from datasets import load_dataset
    _collect(load_dataset("google/fleurs", "ko_kr", split=f"test[:{N_VOICE}]"))
except Exception as e:
    log(f"fleurs failed ({str(e)[:100]}); trying librispeech")
    from datasets import load_dataset
    _collect(load_dataset("librispeech_asr", "clean", split=f"test[:{N_VOICE}]"))
log(f"voice clips={len(voice_wavs)}")
assert len(voice_wavs) >= 20, "not enough voice clips"

# ---- 2. build clip set (clean + voice-mixed) ----
with (BASE / 'data/generated/real_music/manifest_real_music.csv').open() as h:
    real_src = {Path(r['path']).name: r['orig_id'].rsplit('_', 1)[0] for r in csv.DictReader(h)}
perfam = {}; real_music = []
with MANIFEST.open(encoding="utf-8-sig") as h:
    for row in csv.DictReader(h):
        gen = row.get("generator", "none") or "none"; fake = int(row.get("music_fake", 0))
        p = Path(row.get("path", "")); p = p if p.is_absolute() else BASE / p
        if fake:
            if gen not in FAKE_GENS: continue
            perfam.setdefault(gen, [])
            if len(perfam[gen]) < N_PER_FAM: perfam[gen].append((str(p), 1, gen))
        else:
            real_music.append((str(p), 0, "real"))
rng.shuffle(real_music); real_clips = real_music[:N_REAL]
fake_clips = [c for v in perfam.values() for c in v]
base_clips = fake_clips + real_clips
log(f"base clips fake={len(fake_clips)} real={len(real_clips)} perfam={ {k: len(v) for k, v in perfam.items()} }")

def load16(p):
    w, _ = librosa.load(p, sr=16000, mono=True); return w.astype(np.float32)
def mix_voice(mw, vw, snr_db):
    n = len(mw)
    vw = np.tile(vw, n // len(vw) + 1)[:n] if len(vw) < n else vw[:n]
    mp = np.sqrt(np.mean(mw ** 2) + 1e-9); vp = np.sqrt(np.mean(vw ** 2) + 1e-9)
    vw = vw * ((mp / (10 ** (snr_db / 20))) / vp)
    mix = mw + vw; peak = float(np.max(np.abs(mix))) + 1e-9
    return (mix * min(1.0, 0.97 / peak)).astype(np.float32)

CLIPDIR = BASE / "harness_clips"; CLIPDIR.mkdir(exist_ok=True)
rows = []; idx = 0
for (p, fake, gen) in base_clips:
    try: mw = load16(p)
    except Exception: continue
    if mw.size < 1600 or float(np.max(np.abs(mw))) < 1e-4: continue
    cp = CLIPDIR / f"c_{idx:05d}.wav"; sf.write(cp, mw, 16000)
    rows.append({"path": str(cp), "fake": fake, "gen": gen, "voice_mixed": 0}); idx += 1
    vw = voice_wavs[int(rng.integers(len(voice_wavs)))]; snr = float(rng.uniform(-5, 10))
    vp_ = CLIPDIR / f"v_{idx:05d}.wav"; sf.write(vp_, mix_voice(mw, vw, snr), 16000)
    rows.append({"path": str(vp_), "fake": fake, "gen": gen, "voice_mixed": 1}); idx += 1
log(f"total clips={len(rows)}")
(OUT / 'rows.json').write_text(json.dumps(rows))
state.update(stage="demucs", n=len(rows)); save()

# ---- 3. demucs ----
def load_demucs():
    orig = torch.load
    def tl(*a, **k): k.setdefault("weights_only", False); return orig(*a, **k)
    torch.load = tl
    try:
        if (ASSETS / "htdemucs").exists():
            return get_model("htdemucs", repo=ASSETS / "htdemucs").cpu().eval()
        return get_model("htdemucs").cpu().eval()  # download from internet
    finally:
        torch.load = orig
def accompaniment(path, model):
    wav = load_track(Path(path), model.audio_channels, model.samplerate).float()
    mono = wav.mean(0); mean, std = mono.mean(), mono.std()
    if float(std) < 1e-8: raise ValueError("silent")
    norm = (wav - mean) / std
    with torch.inference_mode():
        src = apply_model(model, norm[None], device=DEVICE, shifts=0, split=True, overlap=0.25, progress=False)[0]
    src = src * std + mean
    mus = torch.stack([src[i] for i, n in enumerate(model.sources) if n != "vocals"]).sum(0).mean(0, keepdim=True)
    mus = torchaudio.functional.resample(mus, model.samplerate, 16000)[0]
    voc = src[model.sources.index('vocals')].mean(0, keepdim=True); voc = torchaudio.functional.resample(voc, model.samplerate, 16000)[0]
    return mus.cpu().numpy().astype(np.float32), (mus + voc).cpu().numpy().astype(np.float32)
dm = load_demucs(); stem_wavs = []; full_wavs = []
for i, r in enumerate(rows):
    cp = CACHE / f"a_{i:05d}.npz"
    if cp.exists():
        with np.load(cp) as z: s, f = z["s"], z["f"]
    else:
        s, f = accompaniment(r["path"], dm); np.savez(cp, s=s, f=f)
    stem_wavs.append(s); full_wavs.append(f)
    if i % 40 == 0: state["stage"] = f"demucs {i}/{len(rows)}"; save()
del dm
if DEVICE == "cuda": torch.cuda.empty_cache()
log("demucs done")

# ---- 4. SONICS ----
state["stage"] = "sonics"; save()
sys.path.insert(0, str(ASSETS / "vendor")); sys.path.insert(0, str(ASSETS / "sonics_pkg"))
from sonics import HFAudioClassifier
son = HFAudioClassifier.from_pretrained(str(ASSETS / "sonics")).to(DEVICE).eval()
def sonics_fit(w):
    return w[:SONICS_SEG].astype(np.float32) if len(w) >= SONICS_SEG else np.tile(w, SONICS_SEG // max(1, len(w)) + 1)[:SONICS_SEG].astype(np.float32)
@torch.no_grad()
def score_sonics(wavs, bs=16):
    out = []
    for st in range(0, len(wavs), bs):
        b = np.stack([sonics_fit(w) for w in wavs[st:st + bs]])
        out.extend(torch.sigmoid(son(torch.from_numpy(b).to(DEVICE)).float()).reshape(-1).cpu().numpy().tolist())
    return np.asarray(out, dtype=np.float32)
sonics_full = score_sonics(full_wavs); sonics_stem = score_sonics(stem_wavs)
del son
if DEVICE == "cuda": torch.cuda.empty_cache()
log("sonics done")

# ---- 5. MERT features + fixed v4 head ----
state["stage"] = "mert"; save()
from transformers import AutoModel
mert = AutoModel.from_pretrained("m-a-p/MERT-v1-330M", trust_remote_code=True).to(DEVICE).eval()
def _fit(w, n): return w[:n] if len(w) >= n else np.pad(w, (0, n - len(w)))
@torch.no_grad()
def mert_feats(wavs, bs=16, expected_sr=24000):
    cap = []
    def hook(m, i, o): cap.append(o[0] if isinstance(o, (tuple, list)) else o)
    hs = [l.register_forward_hook(hook) for l in mert.encoder.layers]
    feats = []
    try:
        for st in range(0, len(wavs), bs):
            arr = np.stack([_fit(w, SEG) for w in wavs[st:st + bs]]); x = torch.from_numpy(arr).float().to(DEVICE)
            x = torchaudio.functional.resample(x, 16000, expected_sr); cap.clear(); out = mert(x)
            L = torch.stack(list(cap) + [out.last_hidden_state], dim=1)
            feats.append(torch.cat([L.mean(2), L.std(2)], dim=-1).cpu().numpy().astype(np.float32))
            if st % 160 == 0: state["stage"] = f"mert {st}/{len(wavs)}"; save()
    finally:
        for h in hs: h.remove()
    return np.concatenate(feats, 0)
feat_full = mert_feats(full_wavs); feat_stem = mert_feats(stem_wavs)
del mert
if DEVICE == "cuda": torch.cuda.empty_cache()
class Head(nn.Module):
    def __init__(s, nl, ind, hid=256):
        super().__init__(); s.lw = nn.Parameter(torch.ones(nl) / nl)
        s.mlp = nn.Sequential(nn.LayerNorm(ind), nn.Dropout(0.3), nn.Linear(ind, hid), nn.GELU(), nn.Dropout(0.3), nn.Linear(hid, 1))
    def forward(s, f):
        w = torch.softmax(s.lw, 0).view(1, -1, 1); return s.mlp((f * w).sum(1)).squeeze(-1)
specs = json.loads((ASSETS / "mert" / "specs.json").read_text())
head = Head(specs["n_layers"], specs["feat_dim"]).to(DEVICE)
sd = torch.load(ASSETS / "mert" / "music_head_fp16.pt", map_location="cpu")
head.load_state_dict({k: v.float() for k, v in sd.items()}); head.eval()
@torch.no_grad()
def head_prob(feat):
    return torch.sigmoid(head(torch.from_numpy(feat).float().to(DEVICE))).cpu().numpy().astype(np.float32)
mert_full = head_prob(feat_full); mert_stem = head_prob(feat_stem)

# ---- 6. save ----
labels = np.array([r["fake"] for r in rows], dtype=np.float32)
vmix = np.array([r["voice_mixed"] for r in rows], dtype=np.int8)
gens = np.array([r["gen"] for r in rows])
np.savez(OUT / "harness_scores.npz", labels=labels, voice_mixed=vmix, gen=gens,
         mert_full=mert_full, mert_stem=mert_stem, sonics_full=sonics_full, sonics_stem=sonics_stem)
state["stage"] = "done"; state["n"] = len(rows)
state["counts"] = {"clean": int((vmix == 0).sum()), "voice_mixed": int((vmix == 1).sum()),
                   "fake": int((labels == 1).sum()), "real": int((labels == 0).sum())}
save()
log(f"HARNESS DONE {state['counts']}")
