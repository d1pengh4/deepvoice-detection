# 2026-09-01 세션 종료 보고 — 0.8 hard-gate 경로

## 결론

- 리더보드 최고는 `submit_agg_v4.zip`의 **0.7035039259**로 유지된다.
- 한국어 원본 누수를 제거한 XLS-R+AASIST 후보 2개를 확보했다.
- 내부 hard gate는 통과했지만 한국어 fake가 VITS 단일 계열이므로 **0.8 달성 또는 외부 unseen 일반화를 아직 주장할 수 없다**.
- 사용자 결정에 따라 제출 빌드는 보류한다. 모델 성능의 외부 근거가 충분해진 뒤에만 제작한다.

## 이번 세션에서 한 일

1. `export.txt`, `CLAUDE.md`, `.claude/` 하네스, `docs/PROGRESS.md`와 제출 이력을 읽어 전체 맥락을 복원했다.
2. 기존 한국어 파인튜닝 코드에서 train/validation 중복 누수를 발견했다.
3. `scripts/colab_finetune_v3_hardgate.py`를 작성했다.
   - 한국어 원본 선분리
   - split별 독립 VITS 생성
   - 실패/무음 fake 제거
   - clean/noise/phone별 EER 및 real FP gate
4. `src/data/tts_gen.py`에서 VITS 한국어 Uroman 인스턴스를 캐시해 반복 규칙 컴파일 병목을 제거했다.
5. 대규모 증강에서 전화 코덱을 DSP 경로로 실행해 수만 번의 ffmpeg subprocess 병목을 제거했다.
6. L4에서 6,600개 표본, 5 epoch 풀 파인튜닝을 완료했다.
7. epoch 2와 epoch 4 체크포인트를 로컬에 회수하고 해시를 기록했다.
8. 6개 외부 TTS 계열 평가용 `scripts/colab_eval_external_unseen.py`를 작성하고 최신 `AudioDecoder` API를 지원했다.
9. 이후 로컬 arm64/MPS에서 외부 평가를 완료했다. 아래 후속 결과를 최종 판단으로 사용한다.

## 2026-09-02 후속 외부 평가

- 생성기당 60개씩 균형화한 real 360/fake 360 clean 평가:
  - epoch 2 EER 42.22%, real FP 58.33%
  - epoch 4 EER 43.47%, real FP 45.56%
- epoch 4 조건별 비균형 초기 평가: clean 39.0%, noise 38.5%, DSP-phone 41.5%, 실제 ffmpeg-phone 29.5% EER.
- 결론: 두 체크포인트는 외부 hard gate 탈락이며 제출 후보가 아니다.
- 후속 경로: `scripts/colab_finetune_v4_lofo.py`에서 5개 외부 TTS 학습 + Kokoro 완전 홀드아웃을 수행한다. 외부 real도 source 그룹 단위로 분리한다.

## 검증 결과

| epoch | 한국어 EER (clean/noise/phone) | real FP (clean/noise/phone) | 상태 |
|---:|---:|---:|---|
| 0 | 1.75/2.0/2.0% | 3.0/2.0/1.5% | gate 경계 탈락 |
| 1 | 0.25/1.0/0.5% | 0/0/0% | 통과 |
| 2 | 0/0/0% | 0/1.0/0% | 통과·보존 |
| 3 | 0/0/0% | 0/3.0/0.5% | 통과, FP 악화 |
| 4 | 0/0/0% | 0/0.5/0% | 통과·현재 후보 |

## 보존 자산

- `models_robust/hardgate_ep4.pt` — SHA-256 `454b7a2d36daa2733d74ba1397f795370a98438699e0746177bf94c5fd4fe5a1`
- `models_robust/hardgate_ep2.pt` — SHA-256 `704f474ebe9ed14dd01a198ad59fd038012a8c3736030ce0584e0c356d4048b2`
- `scripts/colab_finetune_v3_hardgate.py`
- `scripts/colab_eval_external_unseen.py`

## 다음 세션 첫 작업

1. 604MB 체크포인트 전달을 Google Drive, HF private repo 또는 충분히 작은 분할 업로드로 안정화한다.
2. epoch 4를 평가 전용 외부 데이터에서 측정한다.
   - ElevenLabs, Polly, Kokoro, Hume, Luvvoice, Speechify
   - clean, SNR10, DSP phone, 실제 ffmpeg GSM/G.711
3. 통과 기준: 외부 pooled EER 및 계열별 EER, real FP를 보고 결정한다. 동일 VITS 결과는 채택 근거에서 제외한다.
4. 독립 한국어 real 소스에서 FP를 재측정한다.
5. DF-Arena와 샘플별 오류 상관을 측정해 조건부 결합이 실제로 단일 모델보다 좋은지 확인한다.
6. 위 검증을 통과하기 전에는 제출 ZIP을 만들지 않는다.

## 운영 상태

- 명명된 Colab 세션 `unseen`은 종료했다.
- CLI 세션 상태 파일은 비어 있다. `colab sessions`에 별칭 없는 `[?]` 런타임이 표시됐으나 제어 가능한 세션 이름이 없어 추가 작업을 실행하지 않았다.
