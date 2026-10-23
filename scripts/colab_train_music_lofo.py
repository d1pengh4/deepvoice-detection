#!/usr/bin/env python3
"""Multi-generator LOFO (Leave-One-Family-Out) 음악 게이트 — 처방 검증.

1차 게이트(단일 MusicGen 학습→AudioLDM2 unseen)는 EER 0.286으로 FAIL.
처방: 여러 생성기 계열로 학습해 생성기-불변 특징을 강제.
이 스크립트: MERT 특징 1회 추출 → 각 fake 생성기를 홀드아웃하고
나머지 계열로 학습, 홀드아웃 계열(unseen)에서 EER 측정. 회전.

핵심 질문: 다생성기 학습이 unseen 계열 EER을 0.286에서 <0.15로 끌어내리는가?
그러면 축 crackable. 아니면 축 capped.

real 음악은 orig_id 해시로 train/val 고정 분리(source-disjoint negative).
실행: colab exec 패턴, result.json 폴링.
"""
import os, sys, json, csv, time, hashlib
from pathlib import Path
import numpy as np

BASE = Path("/content") if Path("/content").exists() else Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("OUT_DIR", str(BASE / "music_lofo_out")))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
MANIFEST = BASE / "data" / "manifest_music_v2.csv"
MUSIC_BB = os.environ.get("MUSIC_BB", "m-a-p/MERT-v1-330M")
SEG = 64600
EPOCHS = int(os.environ.get("EPOCHS", "60"))
SEED = int(os.environ.get("SEED", "0"))

state = {"stage": "start", "backbone": MUSIC_BB}
def save(): RESULT.write_text(json.dumps(state, indent=2, ensure_ascii=False))
def log(m): print(f"[lofo] {m}", flush=True)
save()
def _exc(t, e, tb):
    import traceback
    state["stage"] = "fatal"; state["error"] = "".join(traceback.format_exception(t, e, tb))[-800:]
    save(); sys.__excepthook__(t, e, tb)
sys.excepthook = _exc

try:
    import nnAudio  # noqa
except Exception:
    os.system(f"{sys.executable} -m pip install -q nnAudio")

import torch, torch.nn as nn, librosa
np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- manifest ----------
rows = []
with open(MANIFEST, encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        pp = Path(r.get("path", ""))
        if not pp.is_absolute(): pp = BASE / r.get("path", "")
        rows.append({"path": str(pp), "fake": int(r.get("music_fake", 0)),
                     "gen": r.get("generator", "none") or "none",
                     "orig": r.get("orig_id", "") or r.get("path", "")})
log(f"manifest rows={len(rows)}")

def load_wav(p):
    try:
        w, _ = librosa.load(p, sr=16000, mono=True)
        if w.size < 1600 or float(np.max(np.abs(w))) < 1e-4: return None
        return w.astype(np.float32)
    except Exception: return None

wavs, keep = [], []
for r in rows:
    w = load_wav(r["path"])
    if w is not None: wavs.append(w); keep.append(r)
rows = keep
log(f"loaded wavs={len(wavs)}")
state["stage"] = "extract"; state["n"] = len(wavs); save()

# ---------- MERT features (hooks; MERT ignores output_hidden_states) ----------
def _fit(w, n): return w[:n] if len(w) >= n else np.pad(w, (0, n - len(w)))

@torch.no_grad()
def cache_mert(hf_id, wavs, device, batch=16, seg=SEG, expected_sr=24000):
    from transformers import AutoModel
    import torchaudio
    ssl = AutoModel.from_pretrained(hf_id, trust_remote_code=True).to(device).eval()
    cap = []
    def hook(m, i, o): cap.append(o[0] if isinstance(o, (tuple, list)) else o)
    hs = [l.register_forward_hook(hook) for l in ssl.encoder.layers]
    feats = []
    try:
        for i in range(0, len(wavs), batch):
            arr = np.stack([_fit(w, seg) for w in wavs[i:i + batch]])
            x = torch.from_numpy(arr).float().to(device)
            if expected_sr != 16000: x = torchaudio.functional.resample(x, 16000, expected_sr)
            cap.clear(); out = ssl(x)
            lays = list(cap) + [out.last_hidden_state]
            L = torch.stack(lays, dim=1)
            feats.append(torch.cat([L.mean(2), L.std(2)], dim=-1).cpu().numpy().astype(np.float32))
            if (i // batch) % 10 == 0: state["stage"] = f"extract {i}/{len(wavs)}"; save()
    finally:
        for h in hs: h.remove()
    del ssl
    if device == "cuda": torch.cuda.empty_cache()
    return np.concatenate(feats, 0)

t0 = time.time()
feats = cache_mert(MUSIC_BB, wavs, DEVICE)
log(f"features {feats.shape} in {time.time()-t0:.1f}s")
N, Ln, F = feats.shape
state["stage"] = "lofo"; state["feat_shape"] = [int(N), int(Ln), int(F)]; save()

y = np.array([r["fake"] for r in rows], dtype=np.float32)
gen = np.array([r["gen"] for r in rows])
# real train/val hash split (source-disjoint negatives, fixed across rotations)
def h(s): return int(hashlib.md5(str(s).encode()).hexdigest(), 16) % 100
real_is_val = np.array([(y[i] == 0) and (h(rows[i]["orig"]) >= 72) for i in range(N)])  # ~28% real -> val

fake_gens = sorted(set(gen[y == 1]))
log(f"fake generators = {fake_gens}")

Xg = torch.from_numpy(feats).float().to(DEVICE)
yg = torch.from_numpy(y).float().to(DEVICE)

class Head(nn.Module):
    def __init__(self, nl, ind, hid=256, p=0.3):
        super().__init__()
        self.lw = nn.Parameter(torch.ones(nl) / nl)
        self.mlp = nn.Sequential(nn.LayerNorm(ind), nn.Dropout(p), nn.Linear(ind, hid),
                                 nn.GELU(), nn.Dropout(p), nn.Linear(hid, 1))
    def forward(self, f):
        w = torch.softmax(self.lw, 0).view(1, -1, 1)
        return self.mlp((f * w).sum(1)).squeeze(-1)

def eer(scores, labels):
    labels = np.asarray(labels); scores = np.asarray(scores)
    thr = np.sort(np.unique(scores)); P = max(1, (labels == 1).sum()); Ng = max(1, (labels == 0).sum())
    far = np.array([((scores >= t) & (labels == 0)).sum() / Ng for t in thr])
    frr = np.array([((scores < t) & (labels == 1)).sum() / P for t in thr])
    idx = np.argmin(np.abs(far - frr))
    return float((far[idx] + frr[idx]) / 2)

def train_eval(holdout, epochs=EPOCHS):
    rng = np.random.default_rng(SEED)
    is_fake = y == 1
    tr = np.where((is_fake & (gen != holdout)) | ((~is_fake) & (~real_is_val)))[0]
    va = np.where((is_fake & (gen == holdout)) | ((~is_fake) & (real_is_val)))[0]
    # inner-val from train for epoch selection
    perm = rng.permutation(tr); ni = max(1, int(0.15 * len(perm)))
    itr, iva = perm[ni:], perm[:ni]
    model = Head(Ln, F).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
    lf = nn.BCEWithLogitsLoss()
    best, best_sd = 1.0, None
    for ep in range(epochs):
        model.train(); pi = rng.permutation(itr)
        for i in range(0, len(pi), 64):
            b = pi[i:i + 64]; opt.zero_grad()
            loss = lf(model(Xg[b]), yg[b]); loss.backward(); opt.step()
        model.eval()
        with torch.no_grad(): sv = torch.sigmoid(model(Xg[iva])).cpu().numpy()
        ie = eer(sv, y[iva])
        if ie < best: best, best_sd = ie, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_sd); model.eval()
    with torch.no_grad(): allsc = torch.sigmoid(model(Xg)).cpu().numpy()
    ve = eer(allsc[va], y[va])
    # operating point: train-real FPR5%
    trs = allsc[tr][y[tr] == 0]; opthr = float(np.quantile(trs, 0.95))
    vr = allsc[va][y[va] == 0]; vf = allsc[va][y[va] == 1]
    return {"holdout": holdout, "n_train": int(len(tr)), "n_val_fake": int(vf.size),
            "unseen_eer": round(ve, 4),
            "real_fp_at_op": round(float((vr >= opthr).mean()), 4) if vr.size else None,
            "fake_fn_at_op": round(float((vf < opthr).mean()), 4) if vf.size else None,
            "inner_seen_eer": round(best, 4)}

results = []
for g in fake_gens:
    r = train_eval(g)
    log(f"holdout={g:12} unseen_EER={r['unseen_eer']:.4f} (n_train={r['n_train']}, n_holdout_fake={r['n_val_fake']}, real_fp@op={r['real_fp_at_op']})")
    results.append(r)
    state["results"] = results; save()

eers = [r["unseen_eer"] for r in results]
macro = float(np.mean(eers))
state.update({"stage": "done", "macro_unseen_eer": round(macro, 4),
              "PRE_REGISTERED_GATE": {"per_holdout_eer_le": 0.15},
              "n_pass": int(sum(e <= 0.15 for e in eers)), "n_total": len(eers),
              "prev_single_gen_baseline": {"train": "musicgen", "holdout": "audioldm2", "eer": 0.2862}})
save()
log("=" * 60)
log(f"MACRO unseen EER = {macro:.4f}  ({state['n_pass']}/{state['n_total']} holdouts pass ≤0.15)")
log(f"vs 1차 단일생성기 baseline (musicgen→audioldm2) = 0.2862")
log("MULTI-GEN LOFO DONE")
