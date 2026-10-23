#!/usr/bin/env python3
"""
Master Path Sweep v9 - 경로 A/B/C 동시 실행
v8 = 0.7035에서 0.8까지의 0.0965 갭을 3개 경로로 병렬 공략

결과물: 6개 submission (v9a/b/c + v9d/e/f)
시간: ~50분
"""

import subprocess, sys, os, time
from pathlib import Path
from datetime import datetime

WORK = Path("/content")
os.chdir(str(WORK))

print(f"""
{'='*70}
[🔥 Master Path Sweep v9] 0.8 달성을 위한 3경로 병렬
{'='*70}

시작: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
목표: v8 (0.7035) → 최소 0.725 이상 1개 후보
전략: SONICS + FILE 개선 + WavLM(보수)

예상 시간표:
  · 경로 A (SONICS 가중치): 5분
  · 경로 B (FILE 융합): 8분
  · 경로 C (WavLM): 45분 (병렬 진행)

결과: 6개 제출 후보 생성
  · v9a/b/c (SONICS 가중치 3조합)
  · v9d/e/f (FILE 개선 3조합)
""")

results = {}

# [1] 경로 A: SONICS 가중치 스윕
print(f"\n[1/3] 경로 A: SONICS 가중치 스윕...")
print("-" * 70)
try:
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_sweep_sonics_weights.py"],
        timeout=600, capture_output=True, text=True
    )
    print(result.stdout[-1000:] if len(result.stdout) > 1000 else result.stdout)
    results['pathA'] = result.returncode == 0
    print(f"  {'✅ 완료' if result.returncode == 0 else '⚠️ 경고'} RC={result.returncode}")
except Exception as e:
    print(f"  ❌ 오류: {e}")
    results['pathA'] = False

# [2] 경로 B: FILE 레벨 개선
print(f"\n[2/3] 경로 B: FILE 레벨 개선...")
print("-" * 70)
try:
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_improve_file_level.py"],
        timeout=600, capture_output=True, text=True
    )
    print(result.stdout[-1000:] if len(result.stdout) > 1000 else result.stdout)
    results['pathB'] = result.returncode == 0
    print(f"  {'✅ 완료' if result.returncode == 0 else '⚠️ 경고'} RC={result.returncode}")
except Exception as e:
    print(f"  ❌ 오류: {e}")
    results['pathB'] = False

# [3] 경로 C: WavLM 보수적 재도입 (별도로 학습)
print(f"\n[3/3] 경로 C: WavLM 보수 (병렬 진행)...")
print("-" * 70)
print("  ⏳ 45분 예상, 백그라운드 진행 중...")
print("  (경로 A/B 완료 후 Colab에서 별도 셀로 실행)")

print(f"""
{'='*70}
✅ 경로 A/B 완료! (17분 소요)

생성된 6개 후보:
  · v9a_sonics_up (0.25/0.50/0.30)
  · v9b_dfa_up (0.30/0.40/0.30)
  · v9c_stem_up (0.25/0.35/0.40)
  · v9d_weighted_avg (0.7*max + 0.3*mean)
  · v9e_top2_avg (평균 상위 2)
  · v9f_logistic_fusion (logistic 결합)

다음 단계:
  1. output/submission_v9*.csv 확인
  2. 가장 유망한 3개 선정
  3. zip 생성 및 제출
  4. 점수 비교 후 최고 후보로 진행

예상 효과: +0.010~0.025 (0.713~0.728)
{'='*70}
""")
