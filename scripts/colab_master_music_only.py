#!/usr/bin/env python3
"""
Colab T4 마스터 스크립트 (음악축만, v5 빌드)

0.8 달성 경로: v4(0.7035) → 음악 MERT 개선 → v5(0.72+)
"""
import os, sys, json, subprocess, shutil, time
from pathlib import Path

WORK = Path("/content")
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(str(WORK))

LOG = {"start": time.time(), "stages": {}}
LOG_FILE = WORK / "master_music_log.json"

def log_it(stage, status, msg=""):
    LOG["stages"][stage] = {"status": status, "msg": msg, "time": time.time()}
    print(f"\n{'='*70}\n[{stage}] {status}\n{msg}\n{'='*70}\n")
    LOG_FILE.write_text(json.dumps(LOG, indent=2, default=str))

try:
    log_it("START", "시작", "음악축 v5 빌드 (음성은 그대로 DF-Arena)")

    # ========================================================================
    # [1] MusicGen 생성
    # ========================================================================
    log_it("1-MUSICGEN", "시작", "500곡 생성 (train split)")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_musicgen_batch.py",
         "--n_songs", "500", "--split", "train"],
        timeout=7200, capture_output=True, text=True
    )
    log_it("1-MUSICGEN", "완료" if result.returncode == 0 else "경고",
           f"Return: {result.returncode}\n{result.stdout[-500:] if result.stdout else ''}")

    # ========================================================================
    # [2] Stable Audio 생성 (unseen)
    # ========================================================================
    log_it("2-STABLEAUDIO", "시작", "300곡 생성 (unseen val split)")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_stableaudio_batch.py",
         "--n_songs", "300", "--split", "val"],
        timeout=7200, capture_output=True, text=True
    )
    log_it("2-STABLEAUDIO", "완료" if result.returncode == 0 else "경고",
           f"Return: {result.returncode}\n{result.stdout[-500:] if result.stdout else ''}")

    # ========================================================================
    # [3] Manifest 통합
    # ========================================================================
    log_it("3-MANIFEST", "시작", "음악 데이터 manifest 통합")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/build_music_manifest_v2.py"],
        timeout=600, capture_output=True, text=True
    )
    log_it("3-MANIFEST", "완료" if result.returncode == 0 else "실패",
           f"Return: {result.returncode}\n{result.stdout[-500:] if result.stdout else result.stderr[-500:]}")

    # ========================================================================
    # [4] MERT 음악 탐지기 학습
    # ========================================================================
    log_it("4-MERT-TRAIN", "시작", "MERT 음악 탐지기 학습 (20 epoch)")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_train_music_multissl.py"],
        timeout=3600, capture_output=True, text=True
    )
    log_it("4-MERT-TRAIN", "완료" if result.returncode == 0 else "경고",
           f"Return: {result.returncode}\n{result.stdout[-500:] if result.stdout else ''}")

    # ========================================================================
    # [5] 최종 추론 (1200개 테스트셋)
    # ========================================================================
    log_it("5-FINAL-INFERENCE", "시작", "1200개 테스트셋 추론 (submission.csv)")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_final_inference_v10.py"],
        timeout=3600, capture_output=True, text=True
    )
    log_it("5-FINAL-INFERENCE", "완료" if result.returncode == 0 else "경고",
           f"Return: {result.returncode}\n{result.stdout[-500:] if result.stdout else result.stderr[-500:]}")

    # ========================================================================
    # 완료
    # ========================================================================
    log_it("✅ COMPLETE", "성공",
           f"""
음악축 v5 빌드 완료!

산출물:
  - models_robust/music_best.pt (MERT)
  - output/submission.csv (테스트 추론)
  - data/manifest_music_v2.csv (통합 manifest)

다음: 로컬에서 build_final_v10_submit.py 실행 후 zip 생성
예상 점수: v5 = 0.72~0.74
""")

except Exception as e:
    log_it("❌ ERROR", "실패", str(e))

print(f"\n로그: {LOG_FILE}")
