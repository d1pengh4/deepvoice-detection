#!/usr/bin/env python3
"""feat_shard{0..K-1}.npz 병합 + N_SEEDS 헤드 학습 (로컬 CPU, MERT 추출 후 단계).

사용: FEAT_DIR=<dir> K=3 N_SEEDS=5 OUT_DIR=<out> python3 train_from_feat_shards.py
"""
import os, json, hashlib
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

FEAT_DIR = Path(os.environ["FEAT_DIR"])
K = int(os.environ.get("K", "3"))
OUT = Path(os.environ.get("OUT_DIR", str(FEAT_DIR)))
OUT.mkdir(parents=True, exist_ok=True)
N_SEEDS = int(os.environ.get("N_SEEDS", "5"))
EPOCHS = int(os.environ.get("EPOCHS", "80"))
SEED = 0
DEV = "cuda" if torch.cuda.is_available() else "cpu"

parts = [np.load(FEAT_DIR / f"feat_shard{i}.npz", allow_pickle=True) for i in range(K)]
Xs, ys, gs = [p["X"] for p in parts], [p["y"] for p in parts], [p["grp"] for p in parts]
N = sum(len(x) for x in Xs)
L, F = Xs[0].shape[1], Xs[0].shape[2]
X = np.empty((N, L, F), dtype=np.float32)
y = np.empty(N, dtype=np.float32)
grp = np.empty(N, dtype=object)
for i in range(K):
    X[i::K], y[i::K], grp[i::K] = Xs[i], ys[i], gs[i]
print(f"merged X={X.shape} fake={int((y==1).sum())} real={int((y==0).sum())}", flush=True)

def h(s):
    return int(hashlib.md5(str(s).encode()).hexdigest(), 16) % 100
is_val = np.array([h("inner:" + g) >= 85 for g in grp])
itr = np.where(~is_val)[0]; iva = np.where(is_val)[0]
print(f"train={len(itr)} val={len(iva)}", flush=True)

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

Xg = torch.from_numpy(X).float().to(DEV); yg = torch.from_numpy(y).float().to(DEV)
lf = nn.BCEWithLogitsLoss()

def train_one(seed):
    g = np.random.default_rng(seed); torch.manual_seed(seed)
    m = Head(L, F).to(DEV); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=5e-4)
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
    torch.save({k: v.half() for k, v in sd.items()}, OUT / f"music_head_seed{s}_fp16.pt")
    mm = Head(L, F).to(DEV); mm.load_state_dict(sd); mm.eval()
    with torch.no_grad(): ens_val += torch.sigmoid(mm(Xg[iva])).cpu().numpy().astype(np.float64)
    print(f"seed {s}: inner-val EER={be:.4f}", flush=True)
ens_val /= N_SEEDS
ens_eer = eer(ens_val, y[iva])
print(f"ENSEMBLE inner-val EER={ens_eer:.4f}", flush=True)
(OUT / "specs.json").write_text(json.dumps({"backbone": "m-a-p/MERT-v1-330M", "n_layers": int(L), "feat_dim": int(F), "seg": 64600,
    "head": "layersoftmax_mlp_hid256", "n_seeds": N_SEEDS, "trained_on_stems": "clean+voicemixed+degraded_demucs",
    "voice_mix_frac": 0.6, "degrade_frac": 0.6, "degrade_level": 2, "n_stems": int(N)}, indent=2))
(OUT / "result.json").write_text(json.dumps({"stage": "done", "n_stems": int(N), "inner_val_eer": round(ens_eer, 4), "per_seed_eer": [round(e, 4) for e in eers], "n_seeds": N_SEEDS}, indent=2))
print("DONE")
