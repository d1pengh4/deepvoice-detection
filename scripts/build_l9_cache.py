#!/usr/bin/env python3
"""L9: L5-recipe stem cache via key remap from stems_all.npz (L6-selection, 250/fam).

New selection = N_PER_FAM=160, N_REAL=600 (L4/L5 recipe). Cache keys c{i}_st/_vst are
positional, so remap old-index keys to new-index keys; missing _vst are computed
locally with demucs (voice-mix picks replicated: vrng(999), n_voice, VMIX 0.6).
Output: _workspace/stems_l9.npz + l9_needed.txt diagnostics.
"""
import os, sys, csv, json
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent.parent
MANIFEST = BASE / "data" / "manifest_music_v2.csv"
SRC = Path(os.environ.get("SRC_CACHE", str(BASE / "_workspace" / "stems_all.npz")))
DST = Path(os.environ.get("DST_CACHE", str(BASE / "_workspace" / "stems_l9.npz")))
FAKE_GENS = {"musicgen", "audioldm1", "audioldm2", "stableaudio", "encodec_music", "dac_music", "riffusion"}
NEW_PER_FAM = int(os.environ.get("N_PER_FAM", "160"))
NEW_REAL = int(os.environ.get("N_REAL", "600"))
OLD_PER_FAM = int(os.environ.get("OLD_PER_FAM", "250"))
OLD_REAL = int(os.environ.get("OLD_REAL", "600"))
N_VOICE = int(os.environ.get("N_VOICE", "200"))
VMIX = float(os.environ.get("VOICE_MIX_FRAC", "0.6"))
SEED = 0

# --- replicate manifest scan (same order as training script) ---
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
rng = np.random.default_rng(SEED); rng.shuffle(real_music)

fams = list(perfam.keys())
old_blocks = [(f, min(len(perfam[f]), OLD_PER_FAM)) for f in fams]
new_blocks = [(f, min(len(perfam[f]), NEW_PER_FAM)) for f in fams]
old_clips = [c for f, n in old_blocks for c in perfam[f][:n]] + real_music[:OLD_REAL]
new_clips = [c for f, n in new_blocks for c in perfam[f][:n]] + real_music[:NEW_REAL]
print(f"fam order: {fams}")
print(f"old={len(old_clips)} (fake {sum(c[1] for c in old_clips)})  new={len(new_clips)} (fake {sum(c[1] for c in new_clips)})")

old_idx = {c[0]: i for i, c in enumerate(old_clips)}
new2old = []
missing_src = []
for i, c in enumerate(new_clips):
    j = old_idx.get(c[0])
    if j is None: missing_src.append((i, c[0]))
    new2old.append(j)
print(f"unmapped new clips: {len(missing_src)}")

# --- voice picks for new selection (vrng(999), same draw order as script) ---
vrng = np.random.default_rng(999)
picks = []
for i in range(len(new_clips)):
    picks.append((int(vrng.integers(N_VOICE)), float(vrng.uniform(-5, 10))) if vrng.random() < VMIX else None)
need_mix = {i for i, p in enumerate(picks) if p is not None}
print(f"new picks: {len(need_mix)}")

# --- remap cache ---
z = np.load(SRC)
st_cache = {k: z[k] for k in z.files}
print(f"src keys: {len(st_cache)}")
out = {}
st_hit = vst_hit = 0
vst_todo = []  # new indices needing a fresh _vst
for i, j in enumerate(new2old):
    if j is None: continue
    if f"c{j}_st" in st_cache: out[f"c{i}_st"] = st_cache[f"c{j}_st"]; st_hit += 1
    if i in need_mix:
        if f"c{j}_vst" in st_cache: out[f"c{i}_vst"] = st_cache[f"c{j}_vst"]; vst_hit += 1
        else: vst_todo.append(i)
print(f"st remap {st_hit}/{len(new_clips)}, vst remap {vst_hit}, vst to compute {len(vst_todo)}")

# --- compute missing _vst locally (needs clip wav + voice wavs) ---
if vst_todo and os.environ.get("SKIP_VST", "0") != "1":
    import librosa, torch, torchaudio
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    voice_wavs = []
    try:
        from datasets import load_dataset, Audio
        import io, soundfile as sf
        ds = load_dataset("google/fleurs", "ko_kr", split=f"test[:{N_VOICE}]")
        try: ds = ds.cast_column("audio", Audio(decode=False))
        except Exception: pass
        for ex in ds:
            a = ex["audio"]
            try:
                if a.get("array") is not None: w, srr = np.asarray(a["array"], dtype=np.float32), a["sampling_rate"]
                elif a.get("bytes") is not None: w, srr = sf.read(io.BytesIO(a["bytes"]), dtype="float32")
                elif a.get("path") and os.path.exists(str(a["path"])): w, srr = sf.read(str(a["path"]), dtype="float32")
                else: continue
            except Exception: continue
            w = np.asarray(w, dtype=np.float32)
            if w.ndim > 1: w = w.mean(axis=1)
            if srr != 16000: w = librosa.resample(w, orig_sr=srr, target_sr=16000)
            if w.size >= 16000 and float(np.max(np.abs(w))) > 1e-3: voice_wavs.append(w.astype(np.float32))
    except Exception as e:
        print(f"voice load failed: {e}")
    print(f"local voices={len(voice_wavs)}")
    dm = get_model("htdemucs").cpu().eval()
    def stem_of(wav):
        w = torch.from_numpy(wav).float()
        if w.dim() == 1: w = w[None]
        w = torchaudio.functional.resample(w, 16000, dm.samplerate)
        if dm.audio_channels == 2 and w.shape[0] == 1: w = w.expand(2, -1).contiguous()
        mono = w.mean(0); mean, std = mono.mean(), mono.std()
        src = apply_model(dm, ((w - mean) / std)[None], device="cpu", shifts=0, split=True, overlap=0.25, progress=False)[0]
        src = src * std + mean
        mus = torch.stack([src[k] for k, n in enumerate(dm.sources) if n != "vocals"]).sum(0).mean(0, keepdim=True)
        return torchaudio.functional.resample(mus, dm.samplerate, 16000)[0].cpu().numpy().astype(np.float32)
    def mix_voice(mw, vw, snr):
        n = len(mw); vw = np.tile(vw, n // len(vw) + 1)[:n] if len(vw) < n else vw[:n]
        mp = np.sqrt(np.mean(mw ** 2) + 1e-9); vp = np.sqrt(np.mean(vw ** 2) + 1e-9)
        vw = vw * ((mp / (10 ** (snr / 20))) / vp); mix = mw + vw
        return (mix * min(1.0, 0.97 / (float(np.max(np.abs(mix))) + 1e-9))).astype(np.float32)
    PART = DST.with_suffix(".part.npz")
    if PART.exists():
        zp = np.load(PART)
        for k in zp.files:
            if k.endswith("_vst") and k not in out: out[k] = zp[k]
        print(f"resumed {sum(1 for k in out if k.endswith('_vst')) - vst_hit} prior fills")
    done = 0
    def save_part():
        np.savez(PART.with_suffix(".tmp.npz"), **{k: v.astype(np.float16) for k, v in out.items() if k.endswith("_vst")})
        os.replace(PART.with_suffix(".tmp.npz"), PART)
    for i in vst_todo:
        if f"c{i}_vst" in out: continue
        p = new_clips[i][0]
        try: mw, _ = librosa.load(p, sr=16000, mono=True)
        except Exception: continue
        vi, snr = picks[i]
        if vi >= len(voice_wavs): continue
        out[f"c{i}_vst"] = stem_of(mix_voice(mw.astype(np.float32), voice_wavs[vi], snr))
        done += 1
        if done % 20 == 0: print(f"vst fill {done}/{len(vst_todo)}", flush=True)
        if done % 40 == 0: save_part()
    save_part()
    print(f"vst computed: {done}")

np.savez(DST, **{k: v.astype(np.float16) for k, v in out.items()})
print(f"saved {DST} keys={len(out)}")
json.dump({"n_new": len(new_clips), "st": st_hit, "vst_remapped": vst_hit,
           "vst_todo": len(vst_todo), "fams": fams}, open(BASE / "_workspace" / "l9_remap.json", "w"), indent=2)
