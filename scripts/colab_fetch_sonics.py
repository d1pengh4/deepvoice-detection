#!/usr/bin/env python3
"""SONICS 데이터셋에서 실제 Suno/Udio 곡을 확보 → 4초/16k 클립 (2026-09-10).

대회 핵심 생성기(Suno/Udio)를 MERT 음악헤드 학습에 넣기 위한 데이터. SONICS(awsaf49/sonics)
fake_songs/part_10.zip(2.7GB) 다운로드 → _suno_/_udio_ mp3 필터 → 각 N곡 4초 윈도우 세그먼트
→ 기존 생성 클립과 동일 규격(16k mono, peak-norm 0.97, 무음드롭). 편향매칭.

출력: /content/sonics_out/{suno,udio}/*.wav + manifest 조각 + result.json.
라이선스: CC-BY-NC-4.0 (비상업, 대회 허용).
"""
import os, sys, json, zipfile, io
from pathlib import Path
import numpy as np

OUT = Path(os.environ.get("OUT_DIR", "/content/sonics_out")); OUT.mkdir(parents=True, exist_ok=True)
RESULT = OUT / "result.json"
N_SUNO = int(os.environ.get("N_SUNO", "220"))
N_UDIO = int(os.environ.get("N_UDIO", "220"))
SR = 16000; SEG = 64600; PART = os.environ.get("PART", "fake_songs/part_10.zip")

state = {"stage": "start"}
def save(): RESULT.write_text(json.dumps(state, indent=2))
def log(m): print(f"[sonics] {m}", flush=True)
save()
def fatal(k, e, tb):
    import traceback; state.update(stage="fatal", error="".join(traceback.format_exception(k, e, tb))[-900:]); save(); sys.__excepthook__(k, e, tb)
sys.excepthook = fatal

import librosa, soundfile as sf
from huggingface_hub import hf_hub_download

state["stage"] = "download"; save()
log(f"downloading {PART} ...")
zp = hf_hub_download(repo_id="awsaf49/sonics", filename=PART, repo_type="dataset",
                     token=os.environ.get("HF_TOKEN"))
log(f"downloaded -> {zp}")
state["stage"] = "scan"; save()

zf = zipfile.ZipFile(zp)
names = [n for n in zf.namelist() if n.lower().endswith(".mp3")]
suno = [n for n in names if "_suno_" in n.lower()]
udio = [n for n in names if "_udio_" in n.lower()]
import random; random.seed(0); random.shuffle(suno); random.shuffle(udio)
log(f"in zip: mp3={len(names)} suno={len(suno)} udio={len(udio)}")

def window(wav):
    if wav.size <= SEG:
        r = SEG // max(1, wav.size) + 1
        return np.tile(wav, r)[:SEG].astype(np.float32)
    off = int(0.3 * wav.size)                 # skip intro
    off = min(off, wav.size - SEG)
    return wav[off:off + SEG].astype(np.float32)

def grab(name_list, gen, n):
    d = OUT / gen; d.mkdir(parents=True, exist_ok=True)
    rows = []; got = 0
    for nm in name_list:
        if got >= n: break
        try:
            raw = zf.read(nm)
            wav, _ = librosa.load(io.BytesIO(raw), sr=SR, mono=True)
            if wav.size < SR or float(np.max(np.abs(wav))) < 1e-3: continue
            w = window(wav)
            peak = float(np.max(np.abs(w))) + 1e-9
            w = (w * min(1.0, 0.97 / peak)).astype(np.float32)
            stem = Path(nm).stem
            fp = d / f"{stem}.wav"; sf.write(fp, w, SR)
            rows.append({"path": f"data/generated/{gen}/{stem}.wav", "label": 1, "has_voice": 0,
                         "has_music": 1, "voice_fake": "", "music_fake": 1, "source": "sonics",
                         "generator": gen, "orig_id": stem, "lang": "none", "sr": SR,
                         "dur": round(SEG / SR, 2), "codec": "", "split": "train", "notes": "ai_music_real"})
            got += 1
            if got % 50 == 0: state["stage"] = f"{gen} {got}/{n}"; save()
        except Exception as e:
            continue
    return rows, got

state["stage"] = "extract"; save()
rs, ns = grab(suno, "suno", N_SUNO)
ru, nu = grab(udio, "udio", N_UDIO)
import csv
for gen, rows in [("suno", rs), ("udio", ru)]:
    with open(OUT / gen / f"manifest_{gen}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
state.update(stage="done", suno=ns, udio=nu,
             zip_suno=len(suno), zip_udio=len(udio))
save()
log(f"DONE suno={ns} udio={nu}")
