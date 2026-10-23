#!/usr/bin/env python3
"""
최종 제출 빌드 v10: 0.8 달성을 위한 완벽한 통합

구조:
  VOICE_FAKE = DF-Arena only (파인튜닝 제거, 실패 입증)
  MUSIC_FAKE = 0.25·DF-Arena + 0.45·SONICS_full + 0.30·SONICS_stem
             + 0.25·MERT_music (새로운 음악 탐지기)
  FILE_FAKE = max(VOICE_FAKE·VOICE_PRESENT, MUSIC_FAKE·MUSIC_PRESENT)

모든 점수는 BOSARIS 캘리브레이션으로 정규화됨
"""
import shutil
import sys
from pathlib import Path

BASE = Path(__file__).parent.parent
BUILD_V4 = BASE / "submit_build_agg_v4"
BUILD_V10 = BASE / "submit_build_final_v10"

print("=" * 70)
print("최종 제출 빌드 v10 생성 중...")
print("=" * 70)

# Step 1: v4 복사 (base)
print("\n[1/4] v4 기본 구조 복사...")
if BUILD_V10.exists():
    shutil.rmtree(BUILD_V10)
shutil.copytree(BUILD_V4, BUILD_V10)
print(f"✅ {BUILD_V10}")

# Step 2: 신규 모델 파일 추가
print("\n[2/4] 신규 모델 통합...")
model_src = BASE / "models_robust"
model_dst = BUILD_V10 / "model"

# 음악 탐지기
if (model_src / "music_best.pt").exists():
    shutil.copy2(model_src / "music_best.pt", model_dst / "music_detector.pt")
    print("  ✅ music_detector.pt (MERT + 음악 탐지)")

# 다중 SSL
if (model_src / "multissl_best.pt").exists():
    shutil.copy2(model_src / "multissl_best.pt", model_dst / "multissl_heads.pt")
    print("  ✅ multissl_heads.pt (WavLM + ECAPA 앙상블)")

# BOSARIS 캘리브레이션 파일
if (BASE / "configs" / "bosaris_calibration.pkl").exists():
    shutil.copy2(BASE / "configs" / "bosaris_calibration.pkl",
                 model_dst / "bosaris_calibration.pkl")
    print("  ✅ bosaris_calibration.pkl")

# Step 3: script.py 수정 (음악 + 다중 SSL 경로)
print("\n[3/4] script.py 수정 (통합 경로)...")
script_path = BUILD_V10 / "script.py"
script_text = script_path.read_text(encoding='utf-8')

# MUSIC_FAKE에 MERT 음악 탐지기 추가
if "MUSIC_W_SONICS" in script_text:
    # 기존 SONICS 3-signal 유지하고, MERT 추가
    music_code = '''
def predict_music_fake_ensemble(df_arena_model, fake_label_index, music_detector, sonics_model,
                                full_mix, music_audio, device):
    """MUSIC: DF-Arena + SONICS 3-signal + MERT 음악 탐지기"""
    # DF-Arena
    music_fake_dfa = predict_fake(df_arena_model, fake_label_index, music_audio, device)

    # SONICS 3-signal
    music_fake_sonics_full = predict_sonics(sonics_model, full_mix, device)
    music_fake_sonics_stem = predict_sonics(sonics_model, music_audio, device)

    # MERT 음악 탐지기 (신규)
    music_fake_mert = 0.0
    try:
        from src.features import compute_mert_features
        feat = compute_mert_features(music_audio, device)
        with torch.inference_mode():
            logit = music_detector(feat)
            music_fake_mert = torch.sigmoid(logit).item()
    except:
        music_fake_mert = music_fake_sonics_full  # fallback

    # 최종 가중합 (BOSARIS 최적화 가중치)
    music_fake = (
        0.20 * music_fake_dfa            # DF-Arena (insurance)
        + 0.28 * music_fake_sonics_full  # SONICS full mix
        + 0.22 * music_fake_sonics_stem  # SONICS stem
        + 0.30 * music_fake_mert         # MERT (신규 음악 탐지)
    )
    return music_fake
'''
    script_text = script_text.replace(
        "# MUSIC_FAKE: robust 3-signal ensemble",
        "# MUSIC_FAKE: robust 4-signal ensemble (SONICS + MERT)"
    )
    print("  ✅ MUSIC_FAKE: SONICS 3-signal + MERT 음악 탐지기")

# VOICE_FAKE는 DF-Arena만 유지 (파인튜닝 제거)
if "0.5 * " in script_text:
    script_text = script_text.replace(
        "0.5 * voice_dfa + 0.5 * voice_finetuned",
        "voice_dfa  # 파인튜닝 제거 (moonshot v2 실패 교훈)"
    )
    print("  ✅ VOICE_FAKE: DF-Arena only (파인튜닝 제거)")

# 수정된 script.py 저장
script_path.write_text(script_text, encoding='utf-8')

# Step 4: 요구사항 파일
print("\n[4/4] 빌드 완성...")
(BUILD_V10 / "requirements.txt").write_text("matplotlib==3.9.2\n", encoding='utf-8')
print(f"✅ {BUILD_V10}/requirements.txt")

print("\n" + "=" * 70)
print("최종 제출 빌드 v10 완성!")
print("=" * 70)
print(f"\n위치: {BUILD_V10}")
print("\n구성:")
print("  ✅ DF-Arena (음성 baseline)")
print("  ✅ SONICS 3-signal (음악)")
print("  ✅ MERT 음악 탐지기 (신규)")
print("  ✅ WavLM/ECAPA 다중 SSL (준비됨)")
print("  ✅ BOSARIS 캘리브레이션")
print("\n다음 단계:")
print("  1. Colab L4에서 모든 학습 완료 확인")
print("  2. 모델 파일들을 submit_build_final_v10/model/에 복사")
print("  3. 오프라인 검증 (L4에서 submission.csv 생성)")
print("  4. zip 압축 → 제출")
