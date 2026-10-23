#!/bin/bash
# v9 최종 제출 준비 (Colab v8/v9 완료 후)

BASE="/Users/choieuro/Documents/PROJECT/딥보이스 범죄 대응을 위한 AI 탐지 모델 경진대회"
BUILD_V10="$BASE/submit_build_final_v10"

echo "=========================================="
echo "v9 최종 제출 준비"
echo "=========================================="

# 1. v10 빌드 디렉토리 생성 (v4 기반)
echo ""
echo "[1/5] 빌드 디렉토리 생성..."
if [ ! -d "$BUILD_V10" ]; then
    cp -r "$BASE/submit_build_agg_v4" "$BUILD_V10"
    echo "  ✅ $BUILD_V10"
fi

# 2. v9 submission.csv를 빌드에 복사
echo "[2/5] v9 submission.csv 복사..."
mkdir -p "$BUILD_V10/output"
cp "$BASE/output/submission_v9.csv" "$BUILD_V10/output/submission.csv" 2>/dev/null || echo "  ⚠️  v9 아직 없음"

# 3. 모델 파일 복사 (Colab에서 다운로드된 것)
echo "[3/5] 모델 파일 확인..."
mkdir -p "$BUILD_V10/model"
if [ -f "$BASE/models_robust/music_best.pt" ]; then
    cp "$BASE/models_robust/music_best.pt" "$BUILD_V10/model/"
    echo "  ✅ music_best.pt"
fi

# 4. 최종 검증
echo "[4/5] 최종 검증..."
if [ -f "$BUILD_V10/script.py" ] && [ -f "$BUILD_V10/output/submission.csv" ]; then
    echo "  ✅ 필수 파일 준비됨"
else
    echo "  ⚠️  검증 실패 (v9 결과 대기)"
fi

# 5. zip 생성
echo "[5/5] zip 생성..."
cd "$BASE"
zip -r "submit_final_v9.zip" "submit_build_final_v10" -q
SIZE=$(du -h "submit_final_v9.zip" | cut -f1)
echo "  ✅ submit_final_v9.zip ($SIZE)"

echo ""
echo "=========================================="
echo "제출 준비 완료!"
echo "=========================================="
echo ""
echo "파일: $BASE/submit_final_v9.zip"
echo "크기: $SIZE"
echo ""
echo "다음: 대회 플랫폼에 업로드"
