#!/usr/bin/env python3
"""음성-혼합 하네스 로컬 스코어러 + 신뢰 게이트.

harness_scores.npz(labels, voice_mixed, gen, mert_full/stem, sonics_full/stem)로
여러 music-fusion 구성의 music-fake EER을 clean / voice_mixed 별로 비교한다.

신뢰 게이트: voice_mixed 서브셋에서 v4(stem-dominant)가 v6full(full-dominant)보다
낮은 EER이면 = 하네스가 LB의 stem>full을 재현 = 신뢰 가능.
(우리 clean-only 캐시는 이를 못 잡았다 — 음성 오염이 핵심이기 때문.)
"""
import sys, numpy as np
from pathlib import Path

P = Path("_workspace/voice_harness/harness_scores.npz")
if len(sys.argv) > 1: P = Path(sys.argv[1])
d = np.load(P, allow_pickle=True)
lab = d["labels"].astype(int); vm = d["voice_mixed"].astype(int); gen = d["gen"].astype(str)
mert_full = d["mert_full"]; mert_stem = d["mert_stem"]
son_full = d["sonics_full"]; son_stem = d["sonics_stem"]

def eer(sc, y):
    sc = np.asarray(sc); y = np.asarray(y); thr = np.sort(np.unique(sc))
    P_ = max(1, (y == 1).sum()); N_ = max(1, (y == 0).sum())
    far = np.array([((sc >= t) & (y == 0)).sum() / N_ for t in thr])
    frr = np.array([((sc < t) & (y == 1)).sum() / P_ for t in thr])
    i = int(np.argmin(np.abs(far - frr))); return float((far[i] + frr[i]) / 2)

def renorm(parts):  # list of (weight, score); renormalise weights to 1
    tot = sum(w for w, _ in parts)
    return sum((w / tot) * s for w, s in parts)

# deployed-config music scores (no DFA in harness -> drop its 0.05, renorm the rest)
configs = {
    "agg_v4(sonics-dom)":  renorm([(0.45, son_full), (0.30, son_stem)]),
    "v4(MERT0.65 stem)":   renorm([(0.25, son_full), (0.05, son_stem), (0.65, mert_stem)]),
    "v6full(MERT full)":   renorm([(0.25, son_full), (0.05, son_stem), (0.65, mert_full)]),
    "v5w(MERT0.85 stem)":  renorm([(0.15, son_full), (0.85, mert_stem)]),
    "mert_stem_only":      mert_stem,
    "mert_full_only":      mert_full,
    "stem+full mean":      0.5 * mert_stem + 0.5 * mert_full,
    "voicegate(stem@vm)":  None,  # filled below
}

subsets = {"ALL": np.ones_like(vm, bool), "clean": vm == 0, "voice_mixed": vm == 1}

def table(title):
    print(f"\n=== {title} : music-fake EER ===")
    hdr = f"{'config':24}" + "".join(f"{s:>13}" for s in subsets)
    print(hdr)
    out = {}
    for name, sc in configs.items():
        if sc is None: continue
        row = []
        for s, m in subsets.items():
            row.append(eer(sc[m], lab[m]))
        out[name] = dict(zip(subsets, row))
        print(f"{name:24}" + "".join(f"{v:13.4f}" for v in row))
    return out

res = table("deployed configs")

print("\n--- 신뢰 게이트 (voice_mixed 서브셋) ---")
v4e = res["v4(MERT0.65 stem)"]["voice_mixed"]
v6e = res["v6full(MERT full)"]["voice_mixed"]
print(f"v4(stem) voice_mixed EER = {v4e:.4f}")
print(f"v6full(full) voice_mixed EER = {v6e:.4f}")
print(f"stem < full (LB 재현)? {'YES ✅ 하네스 신뢰 가능' if v4e < v6e else 'NO ❌ 하네스가 LB를 재현 못함'}")
print(f"(참고) clean 서브셋: v4={res['v4(MERT0.65 stem)']['clean']:.4f} v6full={res['v6full(MERT full)']['clean']:.4f}")

print("\n--- per-generator (voice_mixed) : v4 stem config ---")
vmask = vm == 1; sc = configs["v4(MERT0.65 stem)"]
for g in sorted(set(gen)):
    if g == "real": continue
    m = vmask & ((gen == g) | (gen == "real"))
    print(f"  holdout {g:14}: EER={eer(sc[m], lab[m]):.4f}")
print("\nN:", {k: int(v.sum()) for k, v in subsets.items()}, "| fake", int((lab==1).sum()), "real", int((lab==0).sum()))
