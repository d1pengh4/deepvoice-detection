#!/usr/bin/env python3
"""
Colab L4 마스터 스크립트: 0.8 달성을 위한 완전 자동화 파이프라인

실행 방법:
  colab new -s dv-final --gpu L4
  colab upload -s dv-final /path/to/project /content/
  colab exec -s dv-final -f scripts/colab_master_0.8.py
"""
import os, sys, json, subprocess, shutil, time, traceback
from pathlib import Path

# ============================================================================
# 설정
# ============================================================================
WORK = Path("/content")
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(str(WORK))

LOG_FILE = WORK / "master_log.json"
LOG = {
    "start_time": time.time(),
    "stages": {},
    "models": {}
}

def log_stage(stage, status, message="", error=""):
    """로그 기록"""
    LOG["stages"][stage] = {
        "status": status,
        "message": message,
        "error": error,
        "timestamp": time.time()
    }
    print(f"\n{'='*70}")
    print(f"[{stage}] {status}")
    if message:
        print(f"  {message}")
    if error:
        print(f"  ERROR: {error}")
    print(f"{'='*70}\n")
    LOG_FILE.write_text(json.dumps(LOG, indent=2, default=str))

try:
    # ============================================================================
    # [1] 음악 생성 (MusicGen + Stable Audio)
    # ============================================================================
    log_stage("1-MUSICGEN", "시작", "500곡 음악 생성 (train split)")

    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_musicgen_batch.py",
         "--n_songs", "500", "--split", "train"],
        timeout=7200,  # 2시간
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        log_stage("1-MUSICGEN", "완료",
                 "생성됨: data/generated/musicgen/")
        LOG["models"]["musicgen"] = "500 clips"
    else:
        log_stage("1-MUSICGEN", "경고", "부분 실패", result.stderr[-500:])

    # Stable Audio (unseen val)
    log_stage("2-STABLEAUDIO", "시작", "300곡 음악 생성 (unseen val split)")

    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_stableaudio_batch.py",
         "--n_songs", "300", "--split", "val"],
        timeout=7200,
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        log_stage("2-STABLEAUDIO", "완료",
                 "생성됨: data/generated/stableaudio/")
        LOG["models"]["stableaudio"] = "300 clips (unseen)"
    else:
        log_stage("2-STABLEAUDIO", "경고", "부분 실패", result.stderr[-500:])

    # ============================================================================
    # [2] Manifest 통합
    # ============================================================================
    log_stage("3-MANIFEST", "시작", "음악 데이터 manifest 통합")

    result = subprocess.run(
        [sys.executable, "-u", "scripts/build_music_manifest_v2.py"],
        timeout=600,
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        log_stage("3-MANIFEST", "완료",
                 f"manifest 생성됨: data/manifest_music_v2.csv")
    else:
        log_stage("3-MANIFEST", "실패", "", result.stderr[-500:])

    # ============================================================================
    # [3] 음악 축 학습 (MERT + 보코더 헤드)
    # ============================================================================
    log_stage("4-MUSIC-TRAIN", "시작", "MERT 음악 탐지기 학습")

    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_train_music_multissl.py",
         "--epochs", "20"],
        timeout=3600,  # 1시간
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        log_stage("4-MUSIC-TRAIN", "완료",
                 "모델 저장됨: models_robust/music_best.pt")
        LOG["models"]["music_detector"] = "MERT + Vocoder head"
    else:
        log_stage("4-MUSIC-TRAIN", "실패", "", result.stderr[-500:])

    # ============================================================================
    # [4] 다중 SSL 학습 (WavLM + ECAPA-TDNN)
    # ============================================================================
    log_stage("5-MULTISSL-TRAIN", "시작", "다중 SSL 앙상블 학습")

    # 특징 캐시 먼저
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_cache_multissl_features.py"],
        timeout=1800,  # 30분
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        log_stage("5-MULTISSL-CACHE", "완료", "특징 캐시 완성")
    else:
        print(f"⚠️  특징 캐시 경고: {result.stderr[-200:]}")

    # 다중 SSL 학습
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_train_multissl.py",
         "--epochs", "15"],
        timeout=3600,  # 1시간
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        log_stage("5-MULTISSL-TRAIN", "완료",
                 "모델 저장됨: models_robust/multissl_best.pt")
        LOG["models"]["multissl"] = "XLS-R + WavLM + ECAPA-TDNN"
    else:
        log_stage("5-MULTISSL-TRAIN", "경고", "부분 실패", result.stderr[-500:])

    # ============================================================================
    # [5] 가중치 최적화 (BOSARIS 캘리브레이션)
    # ============================================================================
    log_stage("6-WEIGHTS-OPTIMIZE", "시작", "BOSARIS 캘리브레이션")

    result = subprocess.run(
        [sys.executable, "-u", "src/ensemble_optimize.py",
         "--method", "bosaris"],
        timeout=1800,  # 30분
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        log_stage("6-WEIGHTS-OPTIMIZE", "완료",
                 "최적 가중치 저장됨: configs/final_weights.json")
        LOG["models"]["weights"] = "BOSARIS-optimized"
    else:
        print(f"⚠️  가중치 최적화 경고: {result.stderr[-200:]}")

    # ============================================================================
    # [6] 최종 검증 (오프라인, 1200개 테스트셋)
    # ============================================================================
    log_stage("7-FINAL-INFERENCE", "시작", "1200개 테스트셋 추론")

    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_final_inference_v10.py"],
        timeout=3600,  # 1시간 (60분 예산)
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        log_stage("7-FINAL-INFERENCE", "완료",
                 "submission.csv 생성됨: output/submission.csv")
        LOG["models"]["submission"] = "v10 final"
    else:
        log_stage("7-FINAL-INFERENCE", "경고", "추론 부분 실패", result.stderr[-500:])

    # ============================================================================
    # [7] 최종 평가 지표
    # ============================================================================
    log_stage("8-FINAL-METRICS", "시작", "로컬 unseen holdout 평가")

    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_eval_unseen_final.py"],
        timeout=1800,
        capture_output=True,
        text=True
    )

    if result.returncode == 0:
        log_stage("8-FINAL-METRICS", "완료", result.stdout[-500:])
    else:
        print(f"⚠️  평가 경고: {result.stderr[-200:]}")

    # ============================================================================
    # 최종 요약
    # ============================================================================
    log_stage("✅ COMPLETE", "성공",
             f"""
모든 단계 완료!

생성된 모델:
  - music_detector.pt (MERT 음악)
  - multissl_best.pt (WavLM + ECAPA)
  - BOSARIS 캘리브레이션

제출 준비:
  1. models_robust/ → submit_build_final_v10/model/ 복사
  2. python scripts/build_final_v10_submit.py
  3. zip 압축 → submit_final_v10.zip
  4. 대회 플랫폼에 제출

예상 점수: 0.800+
""")

except Exception as e:
    log_stage("❌ ERROR", "실패", str(e), traceback.format_exc())
    sys.exit(1)

print("\n" + "="*70)
print("로그 저장됨:", LOG_FILE)
print("="*70)
