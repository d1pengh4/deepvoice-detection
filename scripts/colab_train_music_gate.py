#!/usr/bin/env python3
"""음악 축 LOFO 게이트 학습·평가 (real MERT, not stub).

train = MusicGen(fake) + real music  → 학습
val   = AudioLDM2(fake, UNSEEN 계열) + real music → 게이트 (generator-disjoint)

파이프라인:
  1) manifest_music_v2.csv 로드 → wav 로드(16k mono)
  2) MERT-v1-330M 레이어별 mean⊕std 풀링 특징 추출 (src.features_multissl.cache_backbone)
  3) train을 inner-train/inner-val(에폭 선택용)로 분리 — 게이트셋(audioldm2)은 절대 안 건드림
  4) 레이어-softmax + MLP 헤드 BCE 학습, inner-val EER로 best epoch 선택
  5) val(AudioLDM2 unseen) EER + 운용점(train-real FPR 5%)에서 real FP / fake FN
  6) result.json 기록 + fp16 헤드 저장

실행(Colab L4):
  colab install nnAudio
  colab upload -s <s> src.tgz /content/src.tgz ; (VM에서 tar xzf)
  colab upload -s <s> data_music.tgz /content/data_music.tgz ; (tar xzf)
  colab upload -s <s> scripts/colab_train_music_gate.py /content/train_gate.py
  echo 'cd /content && HF_TOKEN=$HF_TOKEN nohup python -u train_gate.py > gate.log 2>&1 &' | colab console -s <s>
  # poll: cat /content/music_gate_out/result.json
"""
import os, sys, json, csv, time
from pathlib import Path
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "0")  # need MERT download once

BASE = Path("/content") if Path("/content").exists() else Path(__file__).resolve().parent.parent
OUT = Path(os.environ.get("OUT_DIR", str(BASE / "music_gate_out")))
OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
MANIFEST = BASE / "data" / "manifest_music_v2.csv"
MUSIC_BB = os.environ.get("MUSIC_BB", "m-a-p/MERT-v1-330M")
SEG = 64600
EPOCHS = int(os.environ.get("EPOCHS", "80"))
SEED = int(os.environ.get("SEED", "0"))

state = {"stage": "start", "backbone": MUSIC_BB}
def save():
    RESULT.write_text(json.dumps(state, indent=2, ensure_ascii=False))
def log(m):
    print(f"[gate] {m}", flush=True)
save()

def _excepthook(exc_type, exc, tb):
    import traceback
    state["stage"] = "fatal"
    state["error"] = "".join(traceback.format_exception(exc_type, exc, tb))[-800:]
    save()
    sys.__excepthook__(exc_type, exc, tb)
sys.excepthook = _excepthook

# nnAudio needed by MERT remote code
try:
    import nnAudio  # noqa
except Exception:
    os.system(f"{sys.executable} -m pip install -q nnAudio")

import torch
import torch.nn as nn
import librosa
np.random.seed(SEED); torch.manual_seed(SEED)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------- load manifest ----------
rows = []
with open(MANIFEST, encoding="utf-8-sig") as f:
    for r in csv.DictReader(f):
        p = r.get("path", "")
        # normalize to local BASE if manifest carries repo-relative paths
        pp = Path(p)
        if not pp.is_absolute():
            pp = BASE / p
        rows.append({"path": str(pp), "fake": int(r.get("music_fake", 0)),
                     "split": r.get("split", ""), "gen": r.get("generator", "none")})
log(f"manifest rows={len(rows)}")

def load_wav(path):
    try:
        w, _ = librosa.load(path, sr=16000, mono=True)
        if w.size < 1600 or float(np.max(np.abs(w))) < 1e-4:
            return None
        return w.astype(np.float32)
    except Exception:
        return None

wavs, keep = [], []
for r in rows:
    w = load_wav(r["path"])
    if w is not None:
        wavs.append(w); keep.append(r)
rows = keep
log(f"loaded wavs={len(wavs)}")
state["stage"] = "extract"; state["n_loaded"] = len(wavs); save()

# ---------- MERT features (inline: per-layer mean⊕std pooling, MERT wants 24k) ----------
def _fit(w, n):
    return w[:n] if len(w) >= n else np.pad(w, (0, n - len(w)))

@torch.no_grad()
def cache_mert(hf_id, wavs, device, batch=16, seg=SEG, expected_sr=24000):
    # MERT custom modeling ignores output_hidden_states -> capture per-layer via hooks.
    from transformers import AutoModel
    import torchaudio
    ssl = AutoModel.from_pretrained(hf_id, trust_remote_code=True).to(device).eval()
    layers = ssl.encoder.layers            # 24 transformer layers, each -> (B,T,H)
    captured = []
    def _hook(mod, inp, outp):
        h = outp[0] if isinstance(outp, (tuple, list)) else outp
        captured.append(h)
    handles = [l.register_forward_hook(_hook) for l in layers]
    feats = []
    try:
        for i in range(0, len(wavs), batch):
            arr = np.stack([_fit(w, seg) for w in wavs[i:i + batch]])
            x = torch.from_numpy(arr).float().to(device)
            if expected_sr != 16000:
                x = torchaudio.functional.resample(x, 16000, expected_sr)
            captured.clear()
            out = ssl(x)
            hs = list(captured)                        # 24 x (B,T,H)
            hs.append(out.last_hidden_state)           # +final -> 25 layers
            hs = torch.stack(hs, dim=1)                # (B, L, T, H)
            f = torch.cat([hs.mean(2), hs.std(2)], dim=-1).cpu().numpy().astype(np.float32)
            feats.append(f)
            if (i // batch) % 10 == 0:
                state["stage"] = f"extract {i+len(arr)}/{len(wavs)}"; save()
    finally:
        for h in handles:
            h.remove()
    del ssl
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(feats, 0)

t0 = time.time()
feats = cache_mert(MUSIC_BB, wavs, DEVICE, batch=16, seg=SEG)  # (N, L, F)
log(f"features {feats.shape} in {time.time()-t0:.1f}s")
N, L, F = feats.shape
state["stage"] = "train"; state["feat_shape"] = [int(N), int(L), int(F)]; save()

y = np.array([r["fake"] for r in rows], dtype=np.float32)
is_val = np.array([r["split"] == "val" for r in rows])
is_train = ~is_val
gen = np.array([r["gen"] for r in rows])

tr_idx = np.where(is_train)[0]
val_idx = np.where(is_val)[0]
# sanity: val must be generator-disjoint (audioldm2 only among fakes)
val_fake_gens = sorted(set(gen[val_idx][y[val_idx] == 1]))
tr_fake_gens = sorted(set(gen[tr_idx][y[tr_idx] == 1]))
log(f"train fake gens={tr_fake_gens} | val fake gens={val_fake_gens}")
assert not (set(val_fake_gens) & set(tr_fake_gens)), "generator leak: val fake gen in train!"

# inner split of train for epoch selection (does NOT touch val gate set)
rng = np.random.default_rng(SEED)
perm = rng.permutation(tr_idx)
n_inner = max(1, int(0.15 * len(perm)))
inner_val = perm[:n_inner]; inner_tr = perm[n_inner:]
log(f"inner_tr={len(inner_tr)} inner_val={len(inner_val)} val_gate={len(val_idx)}")

Xt = torch.from_numpy(feats).float()
yt = torch.from_numpy(y).float()

class Head(nn.Module):
    def __init__(self, n_layers, in_dim, hid=256, p=0.3):
        super().__init__()
        self.lw = nn.Parameter(torch.ones(n_layers) / n_layers)
        self.mlp = nn.Sequential(nn.LayerNorm(in_dim), nn.Dropout(p),
                                 nn.Linear(in_dim, hid), nn.GELU(), nn.Dropout(p),
                                 nn.Linear(hid, 1))
    def forward(self, feat):
        w = torch.softmax(self.lw, dim=0).view(1, -1, 1)
        return self.mlp((feat * w).sum(1)).squeeze(-1)

def _eer_interp(scores, labels):
    thresholds = np.sort(np.unique(scores))
    P = max(1, (labels == 1).sum()); Ngt = max(1, (labels == 0).sum())
    fars, frrs = [], []
    for t in thresholds:
        pred = scores >= t
        far = ((pred) & (labels == 0)).sum() / Ngt
        frr = ((~pred) & (labels == 1)).sum() / P
        fars.append(far); frrs.append(frr)
    fars = np.array(fars); frrs = np.array(frrs)
    diff = fars - frrs
    idx = np.argmin(np.abs(diff))
    return float((fars[idx] + frrs[idx]) / 2)

model = Head(L, F).to(DEVICE)
opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=5e-4)
lossf = nn.BCEWithLogitsLoss()

Xg = Xt.to(DEVICE); yg = yt.to(DEVICE)
best_inner = 1.0; best_state = None; best_ep = -1
for ep in range(EPOCHS):
    model.train()
    bs = 64
    pi = rng.permutation(inner_tr)
    for i in range(0, len(pi), bs):
        b = pi[i:i+bs]
        opt.zero_grad()
        out = model(Xg[b])
        loss = lossf(out, yg[b])
        loss.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        sv = torch.sigmoid(model(Xg[inner_val])).cpu().numpy()
    ie = _eer_interp(sv, y[inner_val])
    if ie < best_inner:
        best_inner = ie; best_ep = ep
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

log(f"best inner-val EER={best_inner:.4f} @ep{best_ep}")
model.load_state_dict(best_state)
model.eval()
with torch.no_grad():
    all_scores = torch.sigmoid(model(Xg)).cpu().numpy()

# ---------- GATE metrics on val (AudioLDM2 unseen) ----------
val_scores = all_scores[val_idx]; val_y = y[val_idx]
val_eer = _eer_interp(val_scores, val_y)

# operating point: threshold @ train-real FPR=5%
tr_real_scores = all_scores[tr_idx][y[tr_idx] == 0]
op_thr = float(np.quantile(tr_real_scores, 0.95))
vr = val_scores[val_y == 0]; vf = val_scores[val_y == 1]
val_real_fp = float((vr >= op_thr).mean()) if vr.size else None
val_fake_fn = float((vf < op_thr).mean()) if vf.size else None

# also report inner-val (seen-generator) EER for contrast
with torch.no_grad():
    inner_scores = all_scores[inner_val]
inner_eer = _eer_interp(inner_scores, y[inner_val])

state.update({
    "stage": "done",
    "best_epoch": int(best_ep),
    "inner_val_eer_seen": round(float(inner_eer), 4),
    "GATE_val_eer_unseen_audioldm2": round(float(val_eer), 4),
    "op_threshold_trainreal_fpr5": round(op_thr, 4),
    "GATE_val_real_fp_at_op": None if val_real_fp is None else round(val_real_fp, 4),
    "val_fake_fn_at_op": None if val_fake_fn is None else round(val_fake_fn, 4),
    "n_train": int(len(tr_idx)), "n_val": int(len(val_idx)),
    "train_fake_gens": tr_fake_gens, "val_fake_gens": val_fake_gens,
    "PRE_REGISTERED_GATE": {"val_eer_le": 0.15, "val_real_fp_le": 0.10},
    "PASS_primary_eer": bool(val_eer <= 0.15),
    "PASS_secondary_fp": bool((val_real_fp is not None) and val_real_fp <= 0.10),
})
save()

# save head fp16 + specs + val scores for later fusion
torch.save({k: v.half() for k, v in best_state.items()}, OUT / "music_head_fp16.pt")
np.savez(OUT / "val_scores.npz", scores=all_scores, y=y, is_val=is_val,
         gen=gen.astype(str), paths=np.array([r["path"] for r in rows]))
(OUT / "specs.json").write_text(json.dumps(
    {"backbone": MUSIC_BB, "n_layers": int(L), "feat_dim": int(F), "seg": SEG}, indent=2))

log("=" * 60)
log(f"GATE unseen(AudioLDM2) EER = {val_eer:.4f}  (pre-reg ≤0.15 → {'PASS' if val_eer<=0.15 else 'FAIL'})")
log(f"     val real FP@op = {val_real_fp}  (pre-reg ≤0.10 → {'PASS' if (val_real_fp is not None and val_real_fp<=0.10) else 'FAIL'})")
log(f"     val fake FN@op = {val_fake_fn}")
log(f"     inner-val (seen musicgen) EER = {inner_eer:.4f}  [contrast]")
log("MUSIC GATE DONE")
