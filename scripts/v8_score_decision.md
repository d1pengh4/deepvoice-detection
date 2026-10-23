# v8 점수 기반 자동 의사결정 가이드

## 점수가 나오면 이 로직으로 진행

---

## 시나리오 1: v8 ≥ 0.735 (성공! 🎉)

**현황:**
- v8이 예상 이상 좋음
- 0.8 달성 가능성 높음

**즉시 실행:**
```bash
# 1시간 예상
colab run scripts/colab_run_v9_ready.py

# 완료 후
bash scripts/prepare_final_submit.sh

# zip 생성: submit_final_v9.zip
# 예상: 0.755~0.78
```

**다음 단계:**
- v9 제출 → 점수 확인
- v9 ≥ 0.75이면 추가 강화 (v10)
- v9 < 0.75이면 다른 축 검토

---

## 시나리오 2: v8 = 0.71~0.735 (중간, 개선 필요)

**현황:**
- v8 예상대로
- 추가 데이터/강화 필요

**즉시 실행:**
```bash
# 2시간 예상
colab run scripts/colab_run_v10_enhanced.py

# 300곡 추가 + MERT 강화
# 예상: +0.02~0.03 → 0.73~0.76

# 완료 후
bash scripts/prepare_final_submit.sh

# zip 생성: submit_final_v10.zip
```

**다음 단계:**
- v10 제출
- v10 ≥ 0.73이면 v9 BOSARIS 실행
- v10 < 0.72이면 시나리오 3

---

## 시나리오 3: v8 < 0.71 (약함, 재진단 필요)

**현황:**
- 음악 전략이 기대 이상 약함
- 근본 원인 분석 필요

**원인 분석:**
1. v8 submission.csv 직접 확인
   - FILE_FAKE_PROB 분포 확인
   - MUSIC_FAKE_PROB vs VOICE_FAKE_PROB 비율
   
2. 로컬 로그 확인
   - v8_final_log.json 확인
   - 생성 성공/실패 여부
   - MERT 학습 로그

**대응:**
```
Option A: v8 로컬 재진단
  - submission.csv 수정 (극단 BOSARIS)
  - submit_v8_fixed.zip 생성
  
Option B: v5 롤백 (안전)
  - submit_final_v5.zip 제출
  - 0.72~0.73 안정성 확보
  
Option C: SSL 도입 (다른 축)
  - WavLM/ECAPA 단독 시도
  - 음성 개선 재검토 (보수적)
```

---

## 점수 확인 체크리스트

```
☐ Dacon 리더보드 새로고침
☐ v8 점수 기록: ________
☐ 위의 시나리오 1/2/3 중 선택
☐ 대응 스크립트 실행 (준비됨)
☐ 다음 제출물 생성 및 제출
☐ 점수 보고 및 반복
```

---

## 예상 시간표

```
v8 제출 완료 → 60분 대기
  ↓
점수 확인 → 의사결정 (5분)
  ↓
시나리오별 실행 (1~2시간)
  ↓
v9/v10 제출 → 60분 대기
  ↓
최종 점수 확인 → 0.75~0.8 범위 기대
```

---

## 목표

```
v8 ≥ 0.73 → v9 BOSARIS → 0.75~0.78 → 최종 0.8 달성!
v8 = 0.71~0.73 → v10 강화 → 0.73~0.76 → 0.8 시도
v8 < 0.71 → 재진단 + 대응 → 0.72~0.75 → 안전화
```
