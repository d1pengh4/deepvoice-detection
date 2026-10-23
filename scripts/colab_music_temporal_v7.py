"""Frozen MERT stem temporal-head screening with source-disjoint LOFO.

Does not build a submission. Saves frame caches and every held-out prediction.
Uses fixed epochs chosen on seen-generator inner validation, with independent controls.
"""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BASE = Path('/content')
OUT = BASE / 'music_temporal_v7'
OUT.mkdir(exist_ok=True)
STATE = {'stage': 'install', 'scope': 'head screening; not full v4 ensemble'}


def save(**fields):
    STATE.update(fields)
    tmp = OUT / 'result.tmp'
    tmp.write_text(json.dumps(STATE, indent=2))
    tmp.replace(OUT / 'result.json')
    print(json.dumps(fields), flush=True)


save()
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'transformers==4.44.2',
                       'demucs==4.0.1', 'librosa', 'soundfile', 'nnAudio', 'scikit-learn'])
import numpy as np
import torch
from torch import nn
import torchaudio
from transformers import AutoModel
from demucs.pretrained import get_model
from demucs.separate import load_track
from demucs.apply import apply_model
from sklearn.metrics import roc_curve
sys.path.insert(0, str(BASE))
from src.music_temporal import TemporalMusicHead

torch.set_num_threads(2)
DEVICE = 'cuda'
GENS = {'musicgen', 'audioldm1', 'audioldm2', 'stableaudio'}
SEG = 64600
EPOCHS = 30


def bucket(g):
    return int(hashlib.md5(g.encode()).hexdigest(), 16) % 100


def eer(y, s):
    assert set(y) == {0, 1} and np.isfinite(s).all()
    fpr, tpr, _ = roc_curve(y, s, drop_intermediate=False)
    fnr = 1 - tpr
    i = np.argmin(abs(fpr - fnr))
    return float((fpr[i] + fnr[i]) / 2)


def main():
    with (BASE / 'data/generated/real_music/manifest_real_music.csv').open() as f:
        originals = {Path(r['path']).name: r['orig_id'].rsplit('_', 1)[0] for r in csv.DictReader(f)}
    rows = []
    with (BASE / 'data/manifest_music_v2.csv').open() as f:
        for r in csv.DictReader(f):
            y = int(r['music_fake'])
            gen = r.get('generator', 'none')
            if y and gen not in GENS:
                continue
            relative = Path(r['path'])
            if relative.is_absolute():
                relative = Path('data/generated') / relative.parent.name / relative.name
            rows.append({'path': str(BASE / relative), 'fake': y, 'gen': gen,
                         'orig': originals[relative.name] if not y else gen + ':' + r['orig_id']})
    (OUT / 'rows.json').write_text(json.dumps(rows, indent=2))
    save(stage='extract', n=len(rows))
    old_load = torch.load
    def trusted_load(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return old_load(*args, **kwargs)
    torch.load = trusted_load
    demucs = get_model('htdemucs').eval().cpu()
    torch.load = old_load
    mert = AutoModel.from_pretrained('m-a-p/MERT-v1-330M', trust_remote_code=True).eval().to(DEVICE)
    cache = OUT / 'frames'
    cache.mkdir(exist_ok=True)
    started = time.time()
    for i, r in enumerate(rows):
        path = cache / f'{i:05d}.npy'
        if path.exists():
            continue
        wav = load_track(Path(r['path']), demucs.audio_channels, demucs.samplerate).float()
        ref = wav.mean(0)
        mean, std = ref.mean(), ref.std()
        if float(std) < 1e-8:
            raise ValueError('Silent input')
        with torch.inference_mode():
            sources = apply_model(demucs, ((wav - mean) / std)[None], device=DEVICE,
                                  shifts=0, split=True, overlap=.25, progress=False)[0]
            sources = sources * std + mean
            stem = sum(sources[j] for j, name in enumerate(demucs.sources) if name != 'vocals').mean(0)
            stem = torchaudio.functional.resample(stem, demucs.samplerate, 16000)
            stem = nn.functional.pad(stem[:SEG], (0, max(0, SEG - len(stem))))
            x = torchaudio.functional.resample(stem, 16000, 24000)[None].to(DEVICE)
            frames = mert(x).last_hidden_state[0].float().cpu().numpy()
        if not np.isfinite(frames).all():
            raise ValueError('Nonfinite frames')
        np.save(path, frames.astype(np.float16))
        if i % 25 == 0:
            save(stage='extract', extracted=i + 1, seconds=round(time.time() - started))
    del mert, demucs
    torch.cuda.empty_cache()
    x = torch.from_numpy(np.stack([np.load(cache / f'{i:05d}.npy') for i in range(len(rows))])).float().to(DEVICE)
    y = np.asarray([r['fake'] for r in rows])
    yg = torch.tensor(y, dtype=torch.float32, device=DEVICE)
    groups = np.asarray([r['orig'] for r in rows])
    gens = np.asarray([r['gen'] for r in rows])
    outer = (y == 0) & np.asarray([bucket(g) >= 72 for g in groups])
    inner = np.asarray([bucket('inner:' + g) for g in groups])
    # Matched controls isolate temporal structure from head capacity/input view changes.
    pooled = torch.cat([x.mean(1), x.std(1, unbiased=False)], dim=1)
    folds = []
    for seed in (0, 1, 2):
        for holdout in sorted(GENS):
            test = np.flatnonzero(outer | ((y == 1) & (gens == holdout)))
            pool = ~outer & ~((y == 1) & (gens == holdout))
            train = np.flatnonzero(pool & (inner < 50))
            val = np.flatnonzero(pool & (inner >= 70))
            cal = np.flatnonzero(pool & (inner >= 50) & (inner < 70))
            partitions = [train, val, cal, test]
            for j, p in enumerate(partitions):
                assert set(y[p]) == {0, 1}
                for q in partitions[j + 1:]:
                    assert not set(groups[p]) & set(groups[q])
            fold = {'seed': seed, 'holdout': holdout, 'models': {}}
            raw = {}
            for name in ('pooled', 'temporal'):
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                model = (TemporalMusicHead(x.shape[2], 128) if name == 'temporal' else
                         nn.Sequential(nn.LayerNorm(pooled.shape[1]), nn.Dropout(.3),
                                       nn.Linear(pooled.shape[1], 256), nn.GELU(),
                                       nn.Dropout(.3), nn.Linear(256, 1))).to(DEVICE)
                def forward(idx):
                    if name == 'pooled':
                        return model(pooled[idx]).flatten()
                    return model(x[idx], torch.ones((len(idx), x.shape[1]), dtype=torch.bool, device=DEVICE))
                opt = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.001)
                best, weights, selected = float('inf'), None, None
                for epoch in range(EPOCHS):
                    model.train()
                    order = rng.permutation(train)
                    for start in range(0, len(order), 32):
                        idx = order[start:start + 32]
                        opt.zero_grad()
                        nn.functional.binary_cross_entropy_with_logits(forward(idx), yg[idx]).backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.)
                        opt.step()
                    model.eval()
                    with torch.no_grad():
                        value = eer(y[val], forward(val).sigmoid().cpu().numpy())
                    if value < best:
                        best, selected = value, epoch
                        weights = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(weights)
                model.eval()
                with torch.no_grad():
                    s = np.concatenate([forward(np.arange(i, min(i + 64, len(y)))).sigmoid().cpu().numpy()
                                        for i in range(0, len(y), 64)])
                raw[name] = s
                threshold = np.quantile(s[cal[y[cal] == 0]], .95)
                fold['models'][name] = {'eer': eer(y[test], s[test]), 'epoch': selected,
                    'real_fp': float((s[test[y[test] == 0]] >= threshold).mean())}
                torch.save(weights, OUT / f'{seed}_{holdout}_{name}.pt')
            np.savez(OUT / f'{seed}_{holdout}.npz', y=y, groups=groups, test=test,
                     train=train, val=val, calibration=cal, **raw)
            folds.append(fold)
            save(stage='lofo', folds=folds)
    mean = {name: float(np.mean([f['models'][name]['eer'] for f in folds])) for name in ('pooled', 'temporal')}
    save(stage='done', macro_eer=mean, eligible_for_external_test=mean['temporal'] < mean['pooled'] - .02)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        import traceback
        save(stage='fatal', error=traceback.format_exc())
        raise
