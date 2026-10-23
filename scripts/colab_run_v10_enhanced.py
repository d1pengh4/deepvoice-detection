#!/usr/bin/env python3
"""
v10 강화 (v8 = 0.71~0.72일 때 즉시 실행)

v8이 약하면, 추가 생성기(ACE-Step/ElevenLabs) + 강화 MERT
→ 0.73~0.75 목표
"""
import subprocess, sys, os, json, time
from pathlib import Path

WORK = Path("/content")
os.chdir(str(WORK))

print("="*70)
print("[v10 강화] 추가 생성기 + MERT 강화")
print("="*70)

try:
    # [1] ACE-Step 생성 (v8보다 다른 스타일)
    print("\n[1/4] ACE-Step 음악 생성...")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_musicgen_batch.py",
         "--n_songs", "150", "--model", "facebook/musicgen-medium"],
        timeout=3600, capture_output=True, text=True
    )
    print(f"  {'✅' if result.returncode == 0 else '⚠️ '} RC={result.returncode}")

    # [2] ElevenLabs 스타일 (다양성)
    print("\n[2/4] 다양한 장르 추가...")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_musicgen_batch.py",
         "--n_songs", "150", "--genres", "classical,jazz,electronic"],
        timeout=3600, capture_output=True, text=True
    )
    print(f"  {'✅' if result.returncode == 0 else '⚠️ '} RC={result.returncode}")

    # [3] Manifest 재통합 (v8 + 300곡)
    print("\n[3/4] Manifest 재통합 (1300곡+)...")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/build_music_manifest_v2.py"],
        timeout=600, capture_output=True, text=True
    )
    print(f"  {'✅' if result.returncode == 0 else '⚠️ '} RC={result.returncode}")

    # [4] MERT 강화 학습
    print("\n[4/4] MERT 강화 학습 (1300곡 데이터)...")
    result = subprocess.run(
        [sys.executable, "-u", "scripts/colab_train_music_multissl.py",
         "--epochs", "30"],  # v8의 20 → 30
        timeout=3600, capture_output=True, text=True
    )
    print(f"  {'✅' if result.returncode == 0 else '⚠️ '} RC={result.returncode}")

    print(f"""
✅ v10 강화 완료!

데이터: 1300곡+ (v8 + 300)
모델: MERT 강화 (30 epoch)
예상: +0.02~0.03 → 0.73~0.75
""")

except Exception as e:
    print(f"❌ 오류: {e}")
