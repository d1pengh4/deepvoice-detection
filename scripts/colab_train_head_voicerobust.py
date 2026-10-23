#!/usr/bin/env python3
"""voice-robust MERT stem 헤드 재학습 (2026-09-09).

문제: 배포 경로는 테스트(음성+음악)를 demucs 분리한 stem에 MERT를 적용하는데,
현재 헤드는 '깨끗한 음악'으로만 학습됨 → train/test 입력 분포 불일치.
처방: demucs로 분리한 현실적 stem(음성 섞인 클립에서 추출)을 학습에 포함해
테스트 시점 입력과 일치시킨다. 배포는 순수 stem 0.65(v4) 유지.

학습 stem = {깨끗 음악 stem} ∪ {음성혼합 → demucs → music stem}. 둘 다 music_fake 라벨.
source-disjoint inner split로 epoch 선택. 산출: music_head_vr_fp16.pt + specs.

ASSETS(/content/music_diag_assets): htdemucs(없으면 다운로드), mert/specs. MERT 백본 HF.
"""
import os, sys, json, csv, subprocess, time, hashlib
from pathlib import Path
import numpy as np

BASE = Path("/content") if Path("/content").exists() else Path(__file__).resolve().parent.parent
ASSETS = BASE / "music_diag_assets"
OUT = Path(os.environ.get("OUT_DIR", str(BASE / "vr_head_out")))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
MANIFEST = BASE / "data" / "manifest_music_v2.csv"
FAKE_GENS = {"musicgen", "audioldm1", "audioldm2", "stableaudio", "encodec_music", "dac_music", "riffusion"}  # L1 winning set + new resynth/diffusion families (suno/udio vocal songs HURT: input mismatch with accompaniment stem)
SEG = 64_600; SEED = 0
N_PER_FAM = int(os.environ.get("N_PER_FAM", "120"))
N_REAL = int(os.environ.get("N_REAL", "400"))
N_VOICE = int(os.environ.get("N_VOICE", "200"))
EPOCHS = int(os.environ.get("EPOCHS", "80"))
VOICE_MIX_FRAC = float(os.environ.get("VOICE_MIX_FRAC", "0.6"))  # fraction of clips also voice-mixed
DEGRADE_FRAC = float(os.environ.get("DEGRADE_FRAC", "0.6"))  # L2: fraction also degraded (phone codec + noise) to match 대회 실환경
EXTRA_PER_FAM = int(os.environ.get("EXTRA_PER_FAM", "0"))  # L8: extra fakes/fam appended AFTER base -> cache keys c0.. stay aligned
EXTRA_REAL = int(os.environ.get("EXTRA_REAL", "0"))        # L8: extra real appended after base selection

state = {"stage": "start"}
def save():
    tmp = RESULT.with_suffix(".tmp"); tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False)); tmp.replace(RESULT)
def log(m): print(f"[vr] {m}", flush=True)
save()
def fatal(k, e, tb):
    import traceback; state.update(stage='fatal', error=''.join(traceback.format_exception(k, e, tb))[-1000:]); save(); sys.__excepthook__(k, e, tb)
sys.excepthook = fatal

try: import demucs  # noqa
except Exception: subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "demucs==4.0.1"])
import librosa, torch, torchaudio
import torch.nn as nn
from demucs.apply import apply_model
from demucs.pretrained import get_model
try:
    from demucs.separate import load_track  # demucs<=4.0.1
except ImportError:
    load_track = None  # demucs>=4.1: in-memory path used instead
DEVICE = os.environ.get("DEV") or ("cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"))
DEM_DEV = os.environ.get("DEMUCS_DEV", DEVICE)  # demucs on MPS is pathologically slow (GLU) -> allow cpu override
rng = np.random.default_rng(SEED); torch.manual_seed(SEED)

# ---- voice ----
state["stage"] = "fetch_voice"; save()
voice_wavs = []
NO_VOICE = os.environ.get("NO_VOICE", "0") == "1"  # fill clean stems only when no voice source available
def _collect(ds):
    from datasets import Audio
    try:
        ds = ds.cast_column("audio", Audio(decode=False))
    except Exception:
        pass
    import io, soundfile as sf
    for ex in ds:
        a = ex["audio"]
        if a.get("array") is not None:
            w = np.asarray(a["array"], dtype=np.float32); srr = a["sampling_rate"]
        else:
            buf, p = a.get("bytes"), a.get("path")
            try:
                if buf is not None:
                    w, srr = sf.read(io.BytesIO(buf), dtype="float32", always_2d=False)
                elif p and os.path.exists(str(p)):
                    w, srr = sf.read(str(p), dtype="float32", always_2d=False)
                else:
                    continue
            except Exception:
                continue
            w = np.asarray(w, dtype=np.float32)
            if w.ndim > 1: w = w.mean(axis=1)
        if srr != 16000: w = librosa.resample(w, orig_sr=srr, target_sr=16000)
        if w.size >= 16000 and float(np.max(np.abs(w))) > 1e-3: voice_wavs.append(w.astype(np.float32))
if NO_VOICE:
    log("NO_VOICE: skipping voice fetch")
else:
    try:
        from datasets import load_dataset
        _collect(load_dataset("google/fleurs", "ko_kr", split=f"test[:{N_VOICE}]"))
    except Exception as e:
        log(f"fleurs failed ({str(e)[:80]}); librispeech")
        from datasets import load_dataset
        _collect(load_dataset("librispeech_asr", "clean", split=f"test[:{N_VOICE}]"))
    assert len(voice_wavs) >= 20
    log(f"voice={len(voice_wavs)}")

# ---- clip set ----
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
            perfam[gen].append((str(p), 1, gen, gen + ":" + p.name))
        else:
            real_music.append((str(p), 0, "real", real_src.get(p.name, p.name)))
rng.shuffle(real_music)
clips = [c for v in perfam.values() for c in v[:N_PER_FAM]] + real_music[:N_REAL]
clips += [c for v in perfam.values() for c in v[N_PER_FAM:N_PER_FAM + EXTRA_PER_FAM]] + real_music[N_REAL:N_REAL + EXTRA_REAL]
log(f"clips fake={sum(1 for c in clips if c[1])} real={sum(1 for c in clips if not c[1])}")
state.update(stage="demucs", n=len(clips)); save()

def load16(p): w, _ = librosa.load(p, sr=16000, mono=True); return w.astype(np.float32)
def mix_voice(mw, vw, snr):
    n = len(mw); vw = np.tile(vw, n // len(vw) + 1)[:n] if len(vw) < n else vw[:n]
    mp = np.sqrt(np.mean(mw ** 2) + 1e-9); vp = np.sqrt(np.mean(vw ** 2) + 1e-9)
    vw = vw * ((mp / (10 ** (snr / 20))) / vp); mix = mw + vw
    return (mix * min(1.0, 0.97 / (float(np.max(np.abs(mix))) + 1e-9))).astype(np.float32)

DEGRADE_LEVEL = int(os.environ.get("DEGRADE_LEVEL", "2"))  # 2=L2(narrowband+mulaw+noise), 3=L3(+reverb/clip/MP3ish, wider)
REVERB_P = float(os.environ.get("REVERB_P", "0"))  # level-2 + optional reverb (L3 overshot; probe the gap)
def degrade(wav, sr=16000):
    """대회 '실환경'(전화망/잡음/압축/잔향) 모사 DSP 열화 — 학습 stem을 열화된 test stem에 맞춘다.
    LEVEL2(L2, 검증됨): narrowband + mu-law + noise. LEVEL3(L3): + reverb + clipping + MP3ish lowpass, 넓은 SNR."""
    from scipy import signal as _sig
    x = wav.astype(np.float32).copy()
    if x.size < 64: return x
    L3 = DEGRADE_LEVEL >= 3
    if (L3 and rng.random() < 0.4) or (not L3 and rng.random() < REVERB_P):  # synthetic room reverb (decaying impulse)
        try:
            rt = float(rng.uniform(0.05, 0.35)); n = int(sr * rt)
            imp = (np.random.randn(n).astype(np.float32) * np.exp(-np.arange(n) / (sr * rt / 4 + 1)))
            imp[0] = 1.0
            x = _sig.fftconvolve(x, imp)[:len(x)].astype(np.float32)
            x = x / (float(np.max(np.abs(x))) + 1e-9)
        except Exception: pass
    if rng.random() < (0.5 if L3 else 0.7):  # telephone narrowband
        try:
            lo = float(rng.choice([200, 300])); hi = float(rng.choice([3400, 3800])) if L3 else 3400.0
            sos = _sig.butter(4, [lo, hi], btype='band', fs=sr, output='sos')
            x = _sig.sosfilt(sos, x).astype(np.float32)
        except Exception: pass
    if L3 and rng.random() < 0.4:  # MP3-ish: lowpass + mild requantization
        try:
            sos = _sig.butter(6, float(rng.uniform(5000, 7000)), btype='low', fs=sr, output='sos')
            x = _sig.sosfilt(sos, x).astype(np.float32)
            lv = float(rng.choice([256, 512])); x = (np.round(x * lv) / lv).astype(np.float32)
        except Exception: pass
    if rng.random() < 0.5:  # mu-law companding
        mu = 255.0
        enc = np.sign(x) * np.log1p(mu * np.minimum(np.abs(x), 1.0)) / np.log1p(mu)
        q = np.round(enc * 128) / 128.0
        x = (np.sign(q) * (1.0 / mu) * ((1.0 + mu) ** np.abs(q) - 1.0)).astype(np.float32)
    if L3 and rng.random() < 0.25:  # hard clipping (saturation)
        th = float(rng.uniform(0.2, 0.6)); x = np.clip(x, -th, th).astype(np.float32)
    if rng.random() < 0.7:  # additive noise at random SNR (L3 wider)
        snr = float(rng.uniform(0 if L3 else 5, 25 if L3 else 20)); p = np.sqrt(np.mean(x ** 2) + 1e-9)
        nz = np.random.randn(len(x)).astype(np.float32)
        nz = nz * (p / (10 ** (snr / 20))) / (np.sqrt(np.mean(nz ** 2)) + 1e-9)
        x = x + nz
    peak = float(np.max(np.abs(x))) + 1e-9
    return (x * min(1.0, 0.97 / peak)).astype(np.float32)

def load_demucs():
    orig = torch.load
    def tl(*a, **k): k.setdefault("weights_only", False); return orig(*a, **k)
    torch.load = tl
    try:
        return get_model("htdemucs", repo=ASSETS / "htdemucs").cpu().eval() if (ASSETS / "htdemucs").exists() else get_model("htdemucs").cpu().eval()
    finally: torch.load = orig
dm = load_demucs()
def stem_of(wav):
    if load_track is not None:
        import soundfile as sf
        tmp = OUT / "_t.wav"; sf.write(tmp, wav, 16000)
        w = load_track(tmp, dm.audio_channels, dm.samplerate).float()
    else:
        w = torch.from_numpy(wav).float()
        if w.dim() == 1: w = w[None]
        w = torchaudio.functional.resample(w, 16000, dm.samplerate)
        if dm.audio_channels == 2 and w.shape[0] == 1: w = w.expand(2, -1).contiguous()
    mono = w.mean(0); mean, std = mono.mean(), mono.std()
    if float(std) < 1e-8: return wav
    try:
        src = apply_model(dm, ((w - mean) / std)[None], device=DEM_DEV, shifts=0, split=True, overlap=0.25, progress=False)[0]
    except Exception:
        src = apply_model(dm, ((w - mean) / std)[None], device="cpu", shifts=0, split=True, overlap=0.25, progress=False)[0]
    src = src * std + mean
    mus = torch.stack([src[i] for i, n in enumerate(dm.sources) if n != "vocals"]).sum(0).mean(0, keepdim=True)
    return torchaudio.functional.resample(mus, dm.samplerate, 16000)[0].cpu().numpy().astype(np.float32)

# build training stems: clean-stem + (fraction) voice-mixed-stem
# STEM_CACHE: demucs output is the bottleneck (~45min) and identical across runs ->
# persist per-clip stems so restarts/later runs skip demucs entirely.
STEM_CACHE = Path(os.environ.get("STEM_CACHE", "/content/stems_cache.npz"))
stems_cache = {}
if STEM_CACHE.exists():
    try:
        z = np.load(STEM_CACHE, allow_pickle=True)
        stems_cache = {k: z[k].astype(np.float32) for k in z.files}
        log(f"stem cache hit: {len(stems_cache)} entries")
    except Exception as e:
        log(f"stem cache unreadable ({str(e)[:60]}); recompute")
        stems_cache = {}
vrng = np.random.default_rng(999)  # dedicated voice-mix rng -> cache-stable choices
voice_pick = {}
for i in range(len(clips)):
    voice_pick[i] = (int(vrng.integers(len(voice_wavs))), float(vrng.uniform(-5, 10))) if (voice_wavs and vrng.random() < VOICE_MIX_FRAC) else None
if os.environ.get("VMIX_CACHED_ONLY", "0") == "1":  # L9: use only remapped mixes; never demucs
    for i in range(len(clips)):
        if voice_pick[i] is not None and f"c{i}_vst" not in stems_cache:
            voice_pick[i] = None
def save_cache():
    tmp = STEM_CACHE.with_suffix(".tmp.npz")
    np.savez(tmp, **{k: v.astype(np.float16) for k, v in stems_cache.items()})
    tmp.replace(STEM_CACHE)
CHUNK_K = int(os.environ.get("CHUNK_K", "1")); CHUNK_I = int(os.environ.get("CHUNK_I", "0"))
START_AT = int(os.environ.get("START_AT", "0"))  # L8: skip base indices -> fill extra clips only (base stems live elsewhere)
SKIP_MISSING = os.environ.get("SKIP_MISSING", "0") == "1"  # train on cached stems only (partial-data interim run)
train_wavs = []; y = []; grp = []; _dirty = 0
for i, (p, fake, gen, g) in enumerate(clips):
    if i < START_AT: continue
    if CHUNK_K > 1 and i % CHUNK_K != CHUNK_I: continue
    k = f"c{i}"
    if SKIP_MISSING and k + "_st" not in stems_cache: continue
    need_mix = voice_pick[i] is not None and k + "_vst" not in stems_cache and not SKIP_MISSING
    mw = None
    if k + "_st" not in stems_cache or need_mix:
        try: mw = load16(p)
        except Exception: continue
        if mw.size < 1600 or float(np.max(np.abs(mw))) < 1e-4: continue
    if k + "_st" in stems_cache:
        st = stems_cache[k + "_st"]
    else:
        st = stem_of(mw); stems_cache[k + "_st"] = st; _dirty += 1
    train_wavs.append(st); y.append(fake); grp.append(g)                  # clean-stem
    if voice_pick[i] is not None:
        if k + "_vst" in stems_cache:
            vst = stems_cache[k + "_vst"]
        elif not SKIP_MISSING:
            vi, snr = voice_pick[i]
            vst = stem_of(mix_voice(mw, voice_wavs[vi], snr)); stems_cache[k + "_vst"] = vst; _dirty += 1
        else:
            continue
        train_wavs.append(vst); y.append(fake); grp.append(g)  # voice-mixed stem
    if rng.random() < DEGRADE_FRAC:
        train_wavs.append(degrade(st)); y.append(fake); grp.append(g)     # L2: degraded stem (phone/noise)
    if i % 40 == 0:
        state["stage"] = f"demucs {i}/{len(clips)}"; save()
        if _dirty: save_cache(); _dirty = 0
if _dirty: save_cache()
if CHUNK_K > 1:
    state.update(stage=f"chunk_done {CHUNK_I}/{CHUNK_K}", n_cache=len(stems_cache)); save(); sys.exit(0)
if os.environ.get("FILL_ONLY", "0") == "1":
    state.update(stage="fill_done", n_cache=len(stems_cache)); save(); sys.exit(0)
stems_cache = {}  # free ~1GB before MERT (features don't need it)
del dm
if DEVICE == "cuda": torch.cuda.empty_cache()
y = np.array(y, dtype=np.float32); grp = np.array(grp)
log(f"train stems={len(train_wavs)} fake={(y==1).sum()} real={(y==0).sum()}")
state.update(stage="mert", n_stems=len(train_wavs)); save()

# ---- MERT features ----
from transformers import AutoModel
mert = AutoModel.from_pretrained("m-a-p/MERT-v1-330M", trust_remote_code=True).to(DEVICE).eval()
def _fit(w, n): return w[:n] if len(w) >= n else np.pad(w, (0, n - len(w)))
FEAT_CKPT = os.environ.get("FEAT_CKPT", "")
@torch.no_grad()
def feats(wavs, bs=int(os.environ.get("FEAT_BS", "8"))):  # 8 default: shared-GPU headroom vs gen jobs
    cap = []
    def hook(m, i, o): cap.append(o[0] if isinstance(o, (tuple, list)) else o)
    hs = [l.register_forward_hook(hook) for l in mert.encoder.layers]
    out = []; done = 0
    if FEAT_CKPT and os.path.exists(FEAT_CKPT):
        prev = np.load(FEAT_CKPT)["X"]; out = [prev]; done = len(prev); log(f"feat ckpt resume at {done}")
    try:
        for st in range(done, len(wavs), bs):
            arr = np.stack([_fit(w, SEG) for w in wavs[st:st + bs]]); x = torch.from_numpy(arr).float().to(DEVICE)
            x = torchaudio.functional.resample(x, 16000, 24000); cap.clear(); o = mert(x)
            L = torch.stack(list(cap) + [o.last_hidden_state], dim=1)
            out.append(torch.cat([L.mean(2), L.std(2)], dim=-1).cpu().numpy().astype(np.float32))
            if st % 160 == 0: state["stage"] = f"mert {st}/{len(wavs)}"; save()
            if FEAT_CKPT and (st // bs) % 40 == 39:
                with open(FEAT_CKPT + ".tmp", "wb") as _f: np.savez(_f, X=np.concatenate(out, 0))
                os.replace(FEAT_CKPT + ".tmp", FEAT_CKPT)
    finally:
        for h in hs: h.remove()
    return np.concatenate(out, 0)
y = np.array(y, dtype=np.float32); grp = np.array(grp)
MERT_K = int(os.environ.get("MERT_K", "1")); MERT_I = int(os.environ.get("MERT_I", "0"))
if MERT_K > 1:
    X = feats(train_wavs[MERT_I::MERT_K])
    np.savez(OUT / f"feat_shard{MERT_I}.npz", X=X, y=y[MERT_I::MERT_K], grp=grp[MERT_I::MERT_K])
    state.update(stage=f"feat_shard_done {MERT_I}/{MERT_K}", n_feat=len(X)); save(); sys.exit(0)
X = feats(train_wavs); del mert
if DEVICE == "cuda": torch.cuda.empty_cache()
N, L, F = X.shape; log(f"feat {X.shape}")
state.update(stage="train", feat_shape=[int(N), int(L), int(F)]); save()

# ---- train head (source-disjoint inner split for epoch sel) ----
def h(s): return int(hashlib.md5(str(s).encode()).hexdigest(), 16) % 100
is_val = np.array([h("inner:" + g) >= 85 for g in grp])
itr = np.where(~is_val)[0]; iva = np.where(is_val)[0]
class Head(nn.Module):
    def __init__(s, nl, ind, hid=256, p=0.3):
        super().__init__(); s.lw = nn.Parameter(torch.ones(nl) / nl)
        s.mlp = nn.Sequential(nn.LayerNorm(ind), nn.Dropout(p), nn.Linear(ind, hid), nn.GELU(), nn.Dropout(p), nn.Linear(hid, 1))
    def forward(s, f):
        w = torch.softmax(s.lw, 0).view(1, -1, 1); return s.mlp((f * w).sum(1)).squeeze(-1)
def eer(sc, yy):
    sc = np.asarray(sc); yy = np.asarray(yy); thr = np.sort(np.unique(sc))
    P = max(1, (yy == 1).sum()); Ng = max(1, (yy == 0).sum())
    far = np.array([((sc >= t) & (yy == 0)).sum() / Ng for t in thr]); frr = np.array([((sc < t) & (yy == 1)).sum() / P for t in thr])
    i = int(np.argmin(np.abs(far - frr))); return float((far[i] + frr[i]) / 2)
Xg = torch.from_numpy(X).float().to(DEVICE); yg = torch.from_numpy(y).float().to(DEVICE)
lf = nn.BCEWithLogitsLoss()
N_SEEDS = int(os.environ.get("N_SEEDS", "1"))  # L5: >1 trains a seed ensemble, saves each head
def train_one(seed):
    g = np.random.default_rng(seed); torch.manual_seed(seed)
    m = Head(L, F).to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=5e-4)
    best, best_sd = 1.0, None
    for ep in range(EPOCHS):
        m.train(); pi = g.permutation(itr)
        for i in range(0, len(pi), 64):
            b = pi[i:i + 64]; opt.zero_grad(); lf(m(Xg[b]), yg[b]).backward(); opt.step()
        m.eval()
        with torch.no_grad(): sv = torch.sigmoid(m(Xg[iva])).cpu().numpy()
        e = eer(sv, y[iva])
        if e < best: best, best_sd = e, {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
    return best, best_sd
eers = []; ens_val = np.zeros(len(iva), dtype=np.float64)
for s in range(N_SEEDS):
    be, sd = train_one(SEED + s)
    eers.append(be)
    torch.save({k: v.half() for k, v in sd.items()}, OUT / (f"music_head_vr_fp16.pt" if N_SEEDS == 1 else f"music_head_seed{s}_fp16.pt"))
    mm = Head(L, F).to(DEVICE); mm.load_state_dict(sd); mm.eval()
    with torch.no_grad(): ens_val += torch.sigmoid(mm(Xg[iva])).cpu().numpy().astype(np.float64)
    log(f"seed {s}: best inner-val EER={be:.4f}")
ens_val /= N_SEEDS
ens_eer = eer(ens_val, y[iva]) if N_SEEDS > 1 else eers[0]
log(f"ENSEMBLE inner-val EER={ens_eer:.4f} (seeds={N_SEEDS}, per-seed={[round(e,4) for e in eers]})")
(OUT / "specs.json").write_text(json.dumps({"backbone": "m-a-p/MERT-v1-330M", "n_layers": int(L), "feat_dim": int(F), "seg": SEG,
    "head": "layersoftmax_mlp_hid256", "n_seeds": N_SEEDS, "trained_on_stems": "clean+voicemixed+degraded_demucs",
    "voice_mix_frac": VOICE_MIX_FRAC, "degrade_frac": DEGRADE_FRAC, "degrade_level": DEGRADE_LEVEL, "n_stems": int(N)}, indent=2))
state.update(stage="done", inner_val_eer=round(ens_eer, 4), per_seed_eer=[round(e, 4) for e in eers], n_seeds=N_SEEDS); save()
log("VR HEAD DONE")
