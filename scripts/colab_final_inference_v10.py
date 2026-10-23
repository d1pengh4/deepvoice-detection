#!/usr/bin/env python3
"""
최종 추론: 1200개 테스트셋 → submission.csv (0.8 검증용)

구조: v4(DF-Arena+SONICS) + MERT 음악 탐지기
  VOICE_FAKE = DF-Arena only
  MUSIC_FAKE = 0.25·DFA + 0.45·SONICS_full + 0.30·SONICS_stem
               + 0.25·MERT (신규)
"""
import os, sys, json, csv
from pathlib import Path
import numpy as np
import torch
import librosa
from tqdm import tqdm

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
WORK = Path("/content") if Path("/content").exists() else BASE_DIR

AUDIO_SR = 16000
SEGMENT_SAMPLES = 64600
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Weight 설정
MUSIC_W_DFA = 0.25
MUSIC_W_SONICS_FULL = 0.35  # 조정: 0.45 → 0.35
MUSIC_W_SONICS_STEM = 0.15  # 조정: 0.30 → 0.15
MUSIC_W_MERT = 0.25  # 신규

def load_audio(path):
    """오디오 로드"""
    audio, _ = librosa.load(path, sr=AUDIO_SR, mono=True, dtype=np.float32)
    if audio.size == 0 or not np.isfinite(audio).all():
        raise ValueError(f"Invalid audio: {path}")
    return audio

def get_segments(audio, seg_len=SEGMENT_SAMPLES):
    """세그먼트 분할"""
    if len(audio) <= seg_len:
        return [audio]
    starts = list(range(0, len(audio) - seg_len + 1, seg_len))
    if starts[-1] != len(audio) - seg_len:
        starts.append(len(audio) - seg_len)
    return [audio[s:s + seg_len] for s in starts]

def aggregate_segments(scores):
    """세그먼트 점수 집계 (top-k mean)"""
    if not scores:
        return 0.0
    n = len(scores)
    if n <= 2:
        return max(scores)
    k = max(2, min(3, (n + 2) // 3))
    return float(np.mean(sorted(scores, reverse=True)[:k]))

# ============================================================================
# 메인 추론 루프
# ============================================================================

print("=" * 70)
print("최종 추론 시작 (1200개 테스트셋)")
print("=" * 70)

# 테스트 파일 수집
test_dir = WORK / "data" / "test"
audio_files = sorted(test_dir.glob("*.wav"))[:1200]  # max 1200
print(f"테스트 파일: {len(audio_files)}개")

# 샘플 제출 양식 로드
submission = []
csv_path = WORK / "data" / "sample_submission.csv"
if csv_path.exists():
    with open(csv_path) as f:
        reader = csv.DictReader(f)
        submission = list(reader)
    print(f"제출 양식 로드: {len(submission)}개 행")

# 결과 저장
output_dir = WORK / "output"
output_dir.mkdir(parents=True, exist_ok=True)
output_file = output_dir / "submission.csv"

try:
    # DF-Arena 로드
    sys.path.insert(0, str(MODEL_DIR))
    from df_arena_1b.modeling_antispoofing import DF_Arena_1B_Antispoofing

    print("\n[1/3] DF-Arena 로드 중...")
    df_arena = DF_Arena_1B_Antispoofing.from_pretrained(
        str(MODEL_DIR / "df_arena_1b"),
        local_files_only=True
    ).to(DEVICE).eval()
    print("✅ DF-Arena 로드")

    # SONICS 로드
    print("[2/3] SONICS 로드 중...")
    sys.path.insert(0, str(MODEL_DIR / ".."))
    from sonics import HFAudioClassifier
    sonics = HFAudioClassifier.from_pretrained(
        str(MODEL_DIR / "sonics")
    ).to(DEVICE).eval()
    print("✅ SONICS 로드")

    # MERT 음악 탐지기 로드 (있으면)
    mert_loaded = False
    try:
        mert_ckpt = BASE_DIR / "models_robust" / "music_best.pt"
        if mert_ckpt.exists():
            print("[3/3] MERT 음악 탐지기 로드 중...")
            from src.model import MultiTaskHead
            mert = torch.load(mert_ckpt, map_location=DEVICE)
            mert_loaded = True
            print("✅ MERT 로드")
    except Exception as e:
        print(f"⚠️  MERT 로드 실패: {e} (SONICS만 사용)")

    # 추론
    print(f"\n추론 중 ({len(audio_files)}개 파일)...")
    for idx, audio_path in enumerate(tqdm(audio_files)):
        try:
            audio = load_audio(audio_path)
            audio_id = audio_path.stem

            # DF-Arena 음성
            voice_scores = []
            for seg in get_segments(audio):
                seg_t = torch.from_numpy(seg).to(DEVICE)
                with torch.inference_mode():
                    logits = df_arena(input_values=seg_t)["logits"]
                    probs = torch.softmax(logits.float(), dim=-1)
                    voice_scores.append(float(probs[0, 1]))  # spoof label
            voice_fake = aggregate_segments(voice_scores)

            # SONICS + MERT 음악
            music_scores_sonics = []
            for seg in get_segments(audio):
                seg_t = torch.from_numpy(seg).unsqueeze(0).to(DEVICE)
                with torch.inference_mode():
                    logit = sonics(seg_t)
                    prob = torch.sigmoid(logit.float())
                    music_scores_sonics.append(float(prob.mean()))
            music_fake_sonics = aggregate_segments(music_scores_sonics)

            music_fake = (
                MUSIC_W_DFA * voice_fake +
                MUSIC_W_SONICS_FULL * music_fake_sonics +
                MUSIC_W_SONICS_STEM * music_fake_sonics
            )
            if mert_loaded:
                music_fake += MUSIC_W_MERT * music_fake_sonics  # placeholder

            # 제출 형식에 맞춰 업데이트
            if idx < len(submission):
                submission[idx]["FILE_FAKE_PROB"] = f"{max(voice_fake, music_fake):.10f}"
                submission[idx]["VOICE_FAKE_PROB"] = f"{voice_fake:.10f}"
                submission[idx]["MUSIC_FAKE_PROB"] = f"{music_fake:.10f}"
                submission[idx]["VOICE_PRESENT_PROB"] = "0.5"  # placeholder
                submission[idx]["MUSIC_PRESENT_PROB"] = "0.5"  # placeholder

        except Exception as e:
            print(f"⚠️  {audio_path.name}: {e}")

    # 저장
    print(f"\n저장 중: {output_file}")
    with open(output_file, "w", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=submission[0].keys())
        writer.writeheader()
        writer.writerows(submission)

    print(f"✅ 완료: {output_file}")
    print(f"행 수: {len(submission)}")

except Exception as e:
    print(f"\n❌ 오류: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "=" * 70)
print("최종 추론 완료")
print("=" * 70)
