#!/usr/bin/env python3
"""Paired LOFO validation for MERT/SONICS full-mix and Demucs-stem views.

This is a diagnostic only. It does not build a submission or replace the deployed head.
Each fake generator is held out in turn; fusion choices are either pre-registered formulas
or selected only on the seen-generator inner validation split.
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np


BASE = Path("/content") if Path("/content").exists() else Path(__file__).resolve().parent.parent
ASSETS = BASE / "music_diag_assets"
OUT = Path(os.environ.get("OUT_DIR", BASE / "music_views_fusion_out"))
OUT.mkdir(parents=True, exist_ok=True)
CACHE = OUT / 'cache'
CACHE.mkdir(exist_ok=True)
RESULT = OUT / "result.json"
MANIFEST = BASE / "data" / "manifest_music_v2.csv"
FAKE_GENS = {"musicgen", "audioldm1", "audioldm2", "stableaudio"}
SEG = 64_600
SONICS_SEG = 80_000
SEED = 0
EPOCHS = 60

state = {"stage": "start", "diagnostic_only": True}


def save_state():
    tmp = RESULT.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    tmp.replace(RESULT)


def log(message):
    print(f"[paired] {message}", flush=True)


save_state()

def fatal(kind, error, tb):
    import traceback
    state.update(stage='fatal', error=''.join(traceback.format_exception(kind, error, tb)))
    save_state()
    sys.__excepthook__(kind, error, tb)

sys.excepthook = fatal

try:
    import nnAudio  # noqa: F401
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "nnAudio"])

try:
    import demucs  # noqa: F401
except Exception:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "demucs==4.0.1"])

import librosa
import torch
import torch.nn as nn
import torchaudio
from demucs.apply import apply_model
from demucs.pretrained import get_model
from demucs.separate import load_track

np.random.seed(SEED)
torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
log(f"device={DEVICE}")


def fit_audio(wav, size):
    if len(wav) >= size:
        return wav[:size].astype(np.float32, copy=False)
    return np.pad(wav, (0, size - len(wav))).astype(np.float32)


def sonics_fit(wav):
    if len(wav) >= SONICS_SEG:
        return wav[:SONICS_SEG].astype(np.float32, copy=False)
    repeats = SONICS_SEG // max(1, len(wav)) + 1
    return np.tile(wav, repeats)[:SONICS_SEG].astype(np.float32)


rows = []
with (BASE / 'data/generated/real_music/manifest_real_music.csv').open() as handle:
    real_sources = {Path(r['path']).name: r['orig_id'].rsplit('_', 1)[0]
                    for r in csv.DictReader(handle)}
with MANIFEST.open(encoding="utf-8-sig") as handle:
    for row in csv.DictReader(handle):
        gen = row.get("generator", "none") or "none"
        fake = int(row.get("music_fake", 0))
        if fake and gen not in FAKE_GENS:
            continue
        path = Path(row.get("path", ""))
        if not path.is_absolute():
            path = BASE / path
        rows.append({
            "path": str(path),
            "fake": fake,
            "gen": gen,
            "orig": real_sources[path.name] if not fake else gen + ':' + (row.get("orig_id", "") or path.name),
        })

full_wavs = []
kept_rows = []
for row in rows:
    try:
        wav, _ = librosa.load(row["path"], sr=16_000, mono=True)
        if len(wav) < 1_600 or float(np.max(np.abs(wav))) < 1e-4:
            raise ValueError(f'invalid audio: {row["path"]}')
        full_wavs.append(wav.astype(np.float32))
        kept_rows.append(row)
    except Exception:
        raise
rows = kept_rows
(OUT / 'rows.json').write_text(json.dumps(rows, indent=2))
log(f"loaded={len(rows)} generators={sorted(set(r['gen'] for r in rows))}")
state.update({"stage": "demucs", "n": len(rows)})
save_state()


def load_demucs():
    original_load = torch.load

    def trusted_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original_load(*args, **kwargs)

    torch.load = trusted_load
    try:
        return get_model("htdemucs", repo=ASSETS / "htdemucs").cpu().eval()
    finally:
        torch.load = original_load


def accompaniment(path, model):
    waveform = load_track(Path(path), model.audio_channels, model.samplerate).float()
    mono = waveform.mean(0)
    mean, std = mono.mean(), mono.std()
    if float(std) < 1e-8:
        raise ValueError(f'silent input in Demucs: {path}')
    normalized = (waveform - mean) / std
    with torch.inference_mode():
        sources = apply_model(
            model, normalized[None], device=DEVICE, shifts=0, split=True,
            overlap=0.25, progress=False,
        )[0]
    sources = sources * std + mean
    music = torch.stack([
        sources[i] for i, name in enumerate(model.sources) if name != "vocals"
    ]).sum(0).mean(0, keepdim=True)
    music = torchaudio.functional.resample(music, model.samplerate, 16_000)[0]
    voice = sources[model.sources.index('vocals')].mean(0, keepdim=True)
    voice = torchaudio.functional.resample(voice, model.samplerate, 16_000)[0]
    return music.cpu().numpy().astype(np.float32), (music + voice).cpu().numpy().astype(np.float32)


demucs_model = load_demucs()
stem_wavs = []
for index, row in enumerate(rows):
    cache_path = CACHE / f'audio_{index:05d}.npz'
    if cache_path.exists():
        with np.load(cache_path) as saved:
            stem, reconstructed = saved['stem'], saved['full']
    else:
        stem, reconstructed = accompaniment(row["path"], demucs_model)
        np.savez(cache_path, stem=stem, full=reconstructed)
    stem_wavs.append(stem)
    full_wavs[index] = reconstructed
    if index % 40 == 0:
        state["stage"] = f"demucs {index}/{len(rows)}"
        save_state()
del demucs_model
if DEVICE == "cuda":
    torch.cuda.empty_cache()
log("demucs complete")


state["stage"] = "sonics"
save_state()
sys.path.insert(0, str(ASSETS / "vendor"))
sys.path.insert(0, str(ASSETS / "sonics_pkg"))
from sonics import HFAudioClassifier

sonics = HFAudioClassifier.from_pretrained(str(ASSETS / "sonics")).to(DEVICE).eval()


@torch.no_grad()
def score_sonics(wavs, batch_size=16):
    scores = []
    for start in range(0, len(wavs), batch_size):
        batch = np.stack([sonics_fit(w) for w in wavs[start:start + batch_size]])
        logits = sonics(torch.from_numpy(batch).to(DEVICE))
        scores.extend(torch.sigmoid(logits.float()).reshape(-1).cpu().numpy().tolist())
        if start % 160 == 0:
            state["stage"] = f"sonics {start}/{len(wavs)}"
            save_state()
    return np.asarray(scores, dtype=np.float32)


sonics_full = score_sonics(full_wavs)
sonics_stem = score_sonics(stem_wavs)
np.savez(OUT / 'sonics_scores.npz', full=sonics_full, stem=sonics_stem)
del sonics
if DEVICE == "cuda":
    torch.cuda.empty_cache()
log("SONICS full/stem complete")


state["stage"] = "mert_full"
save_state()


@torch.no_grad()
def mert_features(wavs, model, expected_sr=24_000, batch_size=16):
    captured = []

    def hook(_module, _inputs, output):
        captured.append(output[0] if isinstance(output, (tuple, list)) else output)

    handles = [layer.register_forward_hook(hook) for layer in model.encoder.layers]
    features = []
    try:
        for start in range(0, len(wavs), batch_size):
            batch = np.stack([fit_audio(w, SEG) for w in wavs[start:start + batch_size]])
            values = torch.from_numpy(batch).float().to(DEVICE)
            values = torchaudio.functional.resample(values, 16_000, expected_sr)
            captured.clear()
            output = model(values)
            layers = torch.stack(list(captured) + [output.last_hidden_state], dim=1)
            pooled = torch.cat([layers.mean(2), layers.std(2)], dim=-1)
            features.append(pooled.cpu().numpy().astype(np.float32))
            if start % 160 == 0:
                state["stage"] = f"mert_features {start}/{len(wavs)}"
                save_state()
    finally:
        for handle in handles:
            handle.remove()
    return np.concatenate(features, axis=0)


from transformers import AutoModel

mert = AutoModel.from_pretrained("m-a-p/MERT-v1-330M", trust_remote_code=True).to(DEVICE).eval()
mert_full = mert_features(full_wavs, mert)
state["stage"] = "mert_stem"
save_state()
mert_stem = mert_features(stem_wavs, mert)
np.save(CACHE / 'mert_full.npy', mert_full)
np.save(CACHE / 'mert_stem.npy', mert_stem)
del mert
if DEVICE == "cuda":
    torch.cuda.empty_cache()
log(f"MERT features full={mert_full.shape} stem={mert_stem.shape}")


labels = np.asarray([r["fake"] for r in rows], dtype=np.float32)
generators = np.asarray([r["gen"] for r in rows])


def hash_bucket(value):
    return int(hashlib.md5(str(value).encode()).hexdigest(), 16) % 100


real_is_val = np.asarray([
    labels[i] == 0 and hash_bucket(rows[i]["orig"]) >= 72 for i in range(len(rows))
])
groups = np.asarray([r['orig'] for r in rows])
assert not set(groups[(labels == 0) & real_is_val]) & set(groups[(labels == 0) & ~real_is_val])
state['split_audit'] = {'real_source_overlap': 0,
                       'real_sources': len(set(groups[labels == 0])),
                       'real_test_clips': int(real_is_val.sum())}
save_state()


class Head(nn.Module):
    def __init__(self, n_layers, in_dim, hidden=256, dropout=0.3):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.ones(n_layers) / n_layers)
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim), nn.Dropout(dropout), nn.Linear(in_dim, hidden),
            nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1),
        )

    def forward(self, features):
        weights = torch.softmax(self.layer_weights, 0).view(1, -1, 1)
        return self.mlp((features * weights).sum(1)).squeeze(-1)


def eer(scores, targets):
    scores = np.asarray(scores)
    targets = np.asarray(targets)
    thresholds = np.sort(np.unique(scores))
    positives = max(1, int((targets == 1).sum()))
    negatives = max(1, int((targets == 0).sum()))
    far = np.asarray([((scores >= t) & (targets == 0)).sum() / negatives for t in thresholds])
    frr = np.asarray([((scores < t) & (targets == 1)).sum() / positives for t in thresholds])
    index = int(np.argmin(np.abs(far - frr)))
    return float((far[index] + frr[index]) / 2)


def sigmoid_scores(model, tensor):
    model.eval()
    with torch.no_grad():
        return torch.sigmoid(model(tensor).float()).cpu().numpy()


def noisy_or(first, second):
    return 1.0 - (1.0 - np.clip(first, 0, 1)) * (1.0 - np.clip(second, 0, 1))


state["stage"] = "lofo_fusion"
save_state()
full_tensor = torch.from_numpy(mert_full).float().to(DEVICE)
stem_tensor = torch.from_numpy(mert_stem).float().to(DEVICE)
label_tensor = torch.from_numpy(labels).float().to(DEVICE)
folds = []

for fold_index, holdout in enumerate(sorted(FAKE_GENS)):
    rng = np.random.default_rng(SEED)
    is_fake = labels == 1
    train_indices = np.where(
        (is_fake & (generators != holdout)) | ((~is_fake) & (~real_is_val))
    )[0]
    test_indices = np.where(
        (is_fake & (generators == holdout)) | ((~is_fake) & real_is_val)
    )[0]
    torch.manual_seed(SEED)
    buckets = np.asarray([hash_bucket('inner:' + g) for g in groups])
    inner_val = train_indices[buckets[train_indices] >= 70]
    calibration = train_indices[(buckets[train_indices] >= 50) & (buckets[train_indices] < 70)]
    inner_train = train_indices[buckets[train_indices] < 50]
    for a, b in ((inner_train, inner_val), (inner_train, calibration),
                 (inner_val, calibration), (train_indices, test_indices)):
        assert not set(groups[a]) & set(groups[b]), 'source leakage'
    assert all(len(set(labels[x])) == 2 for x in (inner_train, inner_val, calibration, test_indices))

    model = Head(mert_full.shape[1], mert_full.shape[2]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    loss_fn = nn.BCEWithLogitsLoss()
    best_eer, best_state = 1.0, None
    for _epoch in range(EPOCHS):
        model.train()
        epoch_indices = rng.permutation(inner_train)
        for start in range(0, len(epoch_indices), 64):
            batch_indices = epoch_indices[start:start + 64]
            optimizer.zero_grad()
            loss = loss_fn(model(full_tensor[batch_indices]), label_tensor[batch_indices])
            loss.backward()
            optimizer.step()
        inner_scores = sigmoid_scores(model, full_tensor[inner_val])
        inner_eer = eer(inner_scores, labels[inner_val])
        if best_state is None or inner_eer < best_eer:
            best_eer = inner_eer
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    score_full = sigmoid_scores(model, full_tensor)
    score_stem = sigmoid_scores(model, stem_tensor)

    # Nested alpha selection uses seen-generator inner validation only.
    alphas = np.linspace(0.0, 1.0, 21)
    alpha_ms = min(alphas, key=lambda a: eer(a * score_stem[inner_val] + (1-a) * sonics_full[inner_val], labels[inner_val]))
    alpha_fs = min(alphas, key=lambda a: eer(a * score_stem[inner_val] + (1-a) * score_full[inner_val], labels[inner_val]))

    candidates = {
        "mert_full": score_full,
        "mert_stem": score_stem,
        "mert_full_stem_mean": 0.5 * score_full + 0.5 * score_stem,
        "mert_full_stem_max": np.maximum(score_full, score_stem),
        "sonics_full": sonics_full,
        "sonics_stem": sonics_stem,
        "v5w_fixed": 0.85 * score_stem + 0.15 * sonics_full,
        "mert_sonics_equal": 0.5 * score_stem + 0.5 * sonics_full,
        "mert_sonics_noisy_or": noisy_or(score_stem, sonics_full),
        "nested_mert_sonics": alpha_ms * score_stem + (1-alpha_ms) * sonics_full,
        "nested_full_stem": alpha_fs * score_stem + (1-alpha_fs) * score_full,
    }
    np.savez(OUT / f'raw_{holdout}.npz', labels=labels, groups=groups,
             inner_train=inner_train, inner_val=inner_val, calibration=calibration,
             test_indices=test_indices, **candidates)
    fold = {
        "holdout": holdout,
        "n_train": int(len(train_indices)),
        "n_test": int(len(test_indices)),
        "inner_seen_eer": round(float(best_eer), 4),
        "selected_alpha_mert_vs_sonics": round(float(alpha_ms), 2),
        "selected_alpha_stem_vs_full": round(float(alpha_fs), 2),
        "score_correlation_test": {
            "mert_stem_vs_full": round(float(np.corrcoef(score_stem[test_indices], score_full[test_indices])[0, 1]), 4),
            "mert_stem_vs_sonics": round(float(np.corrcoef(score_stem[test_indices], sonics_full[test_indices])[0, 1]), 4),
        },
        "candidates": {},
    }
    for name, scores in candidates.items():
        train_real = scores[calibration][labels[calibration] == 0]
        threshold = float(np.quantile(train_real, 0.95))
        test_scores = scores[test_indices]
        test_labels = labels[test_indices]
        real_scores = test_scores[test_labels == 0]
        fake_scores = test_scores[test_labels == 1]
        fold["candidates"][name] = {
            "eer": round(eer(test_scores, test_labels), 4),
            "real_fp_at_train_fpr5": round(float((real_scores >= threshold).mean()), 4),
            "fake_fn_at_train_fpr5": round(float((fake_scores < threshold).mean()), 4),
        }
    folds.append(fold)
    state.update({"stage": f"lofo {fold_index + 1}/{len(FAKE_GENS)}", "folds": folds})
    save_state()
    log(f"holdout={holdout} full={fold['candidates']['mert_full']['eer']:.4f} "
        f"stem={fold['candidates']['mert_stem']['eer']:.4f} "
        f"v5w={fold['candidates']['v5w_fixed']['eer']:.4f}")

candidate_names = list(folds[0]["candidates"])
summary = {}
for name in candidate_names:
    eers = [fold["candidates"][name]["eer"] for fold in folds]
    fps = [fold["candidates"][name]["real_fp_at_train_fpr5"] for fold in folds]
    summary[name] = {
        "macro_eer": round(float(np.mean(eers)), 4),
        "worst_holdout_eer": round(float(np.max(eers)), 4),
        "mean_real_fp": round(float(np.mean(fps)), 4),
        "worst_real_fp": round(float(np.max(fps)), 4),
    }

baseline = summary["mert_stem"]
eligible = []
for name, metrics in summary.items():
    if name in {"mert_stem", "sonics_full", "sonics_stem"}:
        continue
    if (
        metrics["macro_eer"] <= baseline["macro_eer"] - 0.01
        and metrics["worst_holdout_eer"] <= baseline["worst_holdout_eer"] + 0.02
        and all(fold['candidates'][name]['eer'] <= fold['candidates']['mert_stem']['eer'] + 0.02
                for fold in folds)
        and metrics["worst_real_fp"] <= 0.10
    ):
        eligible.append(name)

state.update({
    "stage": "done",
    "folds": folds,
    "summary": summary,
    "gate": {
        "meaning": "screening only; does not evaluate v4 full ensemble or FILE",
        "baseline": "mert_stem",
        "required_macro_eer_improvement": 0.01,
        "max_worst_holdout_regression": 0.02,
        "max_each_holdout_regression": 0.02,
        "max_per_fold_real_fp": 0.10,
        "eligible": eligible,
    },
})
save_state()
log(f"DONE baseline={baseline} eligible={eligible}")
