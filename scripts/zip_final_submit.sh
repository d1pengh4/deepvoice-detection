#!/bin/bash
# 최종 제출 zip 생성 스크립트

BASE_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$BASE_DIR/submit_build_final_v10"
ZIP_FILE="$BASE_DIR/submit_final_v10.zip"

echo "=================================="
echo "최종 제출 zip 생성"
echo "=================================="

# 1. 빌드 디렉토리 확인
if [ ! -d "$BUILD_DIR" ]; then
    echo "❌ 오류: $BUILD_DIR 디렉토리 없음"
    echo "먼저 python scripts/build_final_v10_submit.py를 실행하세요"
    exit 1
fi

# 2. 필수 파일 확인
echo ""
echo "필수 파일 확인..."

REQUIRED_FILES=(
    "script.py"
    "requirements.txt"
    "model/df_arena_1b/pytorch_model.bin"
    "model/htdemucs/state.pkl"
    "model/panns/Cnn14_mAP=0.431.pth"
    "model/sonics/model.pth"
)

for file in "${REQUIRED_FILES[@]}"; do
    if [ ! -f "$BUILD_DIR/$file" ]; then
        echo "  ⚠️  경고: $file 없음"
    else
        echo "  ✅ $file"
    fi
done

# 3. 신규 모델 파일 확인
echo ""
echo "신규 모델 확인..."

MODELS=(
    "model/music_detector.pt"
    "model/multissl_heads.pt"
    "model/bosaris_calibration.pkl"
)

for model in "${MODELS[@]}"; do
    if [ -f "$BUILD_DIR/$model" ]; then
        echo "  ✅ $model"
    else
        echo "  ⚠️  경고: $model 없음 (Colab 완료 후 복사 필요)"
    fi
done

# 4. zip 생성
echo ""
echo "zip 압축 중..."
cd "$BUILD_DIR/.." || exit 1

if [ -f "$ZIP_FILE" ]; then
    echo "  기존 파일 제거: $ZIP_FILE"
    rm "$ZIP_FILE"
fi

zip -r "$(basename "$ZIP_FILE")" "$(basename "$BUILD_DIR")" -q

if [ -f "$ZIP_FILE" ]; then
    SIZE=$(du -h "$ZIP_FILE" | cut -f1)
    echo "  ✅ 생성 완료: $ZIP_FILE ($SIZE)"
    echo ""
    echo "=================================="
    echo "제출 준비 완료!"
    echo "=================================="
    echo ""
    echo "제출 파일: $ZIP_FILE"
    echo "파일 크기: $SIZE"
    echo ""
    echo "다음 단계: 대회 플랫폼에 파일 업로드"
else
    echo "  ❌ zip 생성 실패"
    exit 1
fi
