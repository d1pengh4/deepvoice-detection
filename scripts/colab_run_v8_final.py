#!/usr/bin/env python3
"""v8 최종 실행: 음악 생성기 폭발 + MERT 재학습 + 추론"""
import subprocess, sys, os, json, time
from pathlib import Path

WORK = Path("/content")
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(str(WORK))

LOG = {"start": time.time(), "stages": {}}

def log_stage(stage, status, msg=""):
    LOG["stages"][stage] = {"status": status, "msg": msg}
    print(f"\n{'='*70}\n[{stage}] {status}\n{msg}\n{'='*70}\n")
    Path("v8_final_log.json").write_text(json.dumps(LOG, indent=2, default=str))

try:
    # [1] Stable Audio
    log_stage("1-STABLE-AUDIO", "시작", "300곡")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_stableaudio_batch.py", "--n_songs", "300"],
        timeout=7200, capture_output=True, text=True
    )
    log_stage("1-STABLE-AUDIO", "완료" if result.returncode == 0 else "경고", f"RC={result.returncode}")

    # [2] MusicGen 추가
    log_stage("2-MUSICGEN-ADD", "시작", "200곡 추가")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_musicgen_batch.py", "--n_songs", "200"],
        timeout=7200, capture_output=True, text=True
    )
    log_stage("2-MUSICGEN-ADD", "완료" if result.returncode == 0 else "경고", f"RC={result.returncode}")

    # [3] Manifest 재통합
    log_stage("3-MANIFEST-V8", "시작", "통합")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/build_music_manifest_v2.py"],
        timeout=600, capture_output=True, text=True
    )
    log_stage("3-MANIFEST-V8", "완료" if result.returncode == 0 else "경고", f"RC={result.returncode}")

    # [4] MERT 재학습
    log_stage("4-MERT-V8", "시작", "1000곡 데이터")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_train_music_multissl.py"],
        timeout=3600, capture_output=True, text=True
    )
    log_stage("4-MERT-V8", "완료" if result.returncode == 0 else "경고", f"RC={result.returncode}")

    # [5] 최종 추론
    log_stage("5-INFERENCE-V8", "시작", "1200 테스트")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_final_inference_v10.py"],
        timeout=3600, capture_output=True, text=True
    )
    log_stage("5-INFERENCE-V8", "완료" if result.returncode == 0 else "경고", f"RC={result.returncode}")

    log_stage("✅ V8-DONE", "완료", "submission_v8.csv 준비됨")

except Exception as e:
    log_stage("❌ ERROR", "실패", str(e))

print(f"\n로그: {Path('v8_final_log.json').absolute()}")
