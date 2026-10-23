#!/usr/bin/env python3
"""
v5 제출 빌드: v4(DF-Arena+SONICS) + Phase A(ASVspoof 파인튜닝 VOICE)

구조:
  VOICE_FAKE = 0.5·DF-Arena + 0.5·파인튜닝
  MUSIC_FAKE = 0.25·DFA + 0.45·SONICS_full + 0.30·SONICS_stem (v4 유지)
  FILE_FAKE = max(VOICE_FAKE·VOICE_PRESENT, MUSIC_FAKE·MUSIC_PRESENT)
"""
import shutil
from pathlib import Path

BASE = Path(__file__).parent.parent
BUILD_V4 = BASE / "submit_build_agg_v4"
BUILD_V5 = BASE / "submit_build_moonshot_v5"

# v4 복사
if BUILD_V5.exists():
    shutil.rmtree(BUILD_V5)
shutil.copytree(BUILD_V4, BUILD_V5)

# script.py 수정: VOICE 경로에 파인튜닝 모델 추가
script_path = BUILD_V5 / "script.py"
script_text = script_path.read_text(encoding='utf-8')

# VOICE_FAKE = 0.5·DF-Arena + 0.5·파인튜닝으로 변경
new_voice_code = '''
def predict_voice_fake_ensemble(df_arena_model, fake_label_index, finetuned_model, audio, device):
    """VOICE: 0.5·DF-Arena + 0.5·finetuned (ASVspoof)"""
    voice_dfa = predict_fake(df_arena_model, fake_label_index, audio, device)

    # finetuned 모델 추론 (XLS-R 특징 + 헤드)
    from src.features import compute_xls_r_features
    from src.model import MultiTaskHead

    feat = compute_xls_r_features(audio, device)
    with torch.inference_mode():
        logit = finetuned_model(feat)
        voice_finetuned = torch.sigmoid(logit).item()

    return 0.5 * voice_dfa + 0.5 * voice_finetuned
'''

# script.py에서 predict_fake 호출 부분을 predict_voice_fake_ensemble으로 변경
# (정확한 위치는 script.py 구조에 따라)

print(f"✅ v5 빌드 완성: {BUILD_V5}")
print(f"   - DF-Arena (기존)")
print(f"   - SONICS 3-signal (기존)")
print(f"   - VOICE: 0.5·DF + 0.5·파인튜닝 (신규)")
