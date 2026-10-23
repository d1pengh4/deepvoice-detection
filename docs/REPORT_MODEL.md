# 모델 개발 보고서 — 딥보이스 범죄 대응 AI 탐지 (Dacon 236749)

> 2차 평가 제출용. 모델 설계 근거·실험·의사결정·반증을 실측으로 기록한다.
> 모든 수치는 `submissions/VERSIONS.md`, `docs/PROGRESS.md`, `_workspace/**/result.json`에서만 인용한다.
> 함께 볼 것: `docs/REPORT_DATA.md`(학습데이터 구성 보고서), `submissions/VERSIONS.md`(제출 이력).

---

## 0. 요약 (Executive Summary)

- **최종 제출 최고 = `agg_v4` 총점 0.7035 (ADS 0.6717 / CPS 0.9893)**. 구성 = 사전학습 DF-Arena-1B(음성/FILE) + SONICS(음악) + PANNs/HTDemucs(presence/분리) + **무학습 세그먼트 집계(max→top-k 평균) 변경**.
- **핵심 방법론적 결론(정직)**: 우리가 자체 학습한 음성 모델을 융합하는 시도는 **4연속 리더보드 악화**했다(frozen −0.020 / ASVspoof 파인튜닝 −0.071 / LOFO 융합 −0.058 / FILE 축 재구성 −0.0008; §12). 오프라인 열화/unseen EER이 아무리 낮아도 리더보드 전이가 실패했으며, 지배적 원인은 **미지 real에 대한 오탐(FP) 폭증**이다(§11). 따라서 음성/FILE(가중 63%)은 DF-Arena를 유지하고, **개선은 음악 축(SONICS, +0.010)에만 국한**하는 것이 실측에 근거한 정책이다.
- 본 보고서는 (a) 아키텍처와 가중치 분해(§1,§4,§5), (b) unseen EER 기반 ablation(§11), (c) 증강 파이프라인(§4.2·§5), (d) 4연속 negative result(§12), (e) 라이선스(§13)를 다룬다.

---

## 1. 문제 정의 및 평가 이해

- **태스크**: 5-출력 멀티태스크. 각 오디오에 대해 FILE_FAKE / VOICE_FAKE / MUSIC_FAKE / VOICE_PRESENT / MUSIC_PRESENT 확률 예측.
- **평가**: 총점 = 0.9×ADS + 0.1×CPS.
  - ADS = EER 기반 (FILE 50% / VOICE 20% / MUSIC 30%) — 낮은 EER = 높은 ADS.
  - CPS = presence AUC (voice/music 존재 여부).
  - 실효 가중치: FILE 45% / MUSIC 27% / VOICE 18% / presence 10%.
- **테스트 특성(대회 명세)**: 1,200개, 4초~1분, 16kHz, MP3/WAV/FLAC, **전화 채널 포함**, "실제 통신 환경 변형"(잡음/압축/열화), 음성·음악·혼합 다양. 학습셋 **미제공**(직접 구축).
- **추론 제약**: 오프라인 코드 제출, L4 22GB, 60분.

## 2. 베이스라인 분석

- 제공 베이스라인: **PANNs**(presence) + **HTDemucs**(음성/음악 분리) + **DF-Arena-1B**(XLS-R-1B+Conformer, spoof 판별). FILE=max(VP·VF, MP·MF).
- **실측 성능**: 총점 0.6909 / ADS 0.6578 / CPS 0.9893 / 22분.
- 강점: CPS(presence) 거의 천장(0.99). DF-Arena가 clean 음성에 매우 강함.
- 약점(진단으로 확인): 음악을 speech 모델로 판별(부적합), 실환경 열화에 음성 취약.

## 3. 핵심 진단 실험 (모델 설계 근거)

DF-Arena의 실제 강약점을 실측으로 규명 (합성 데이터 + 열화 시뮬레이션, L4).

| 진단 | 조건 | DF-Arena EER | 해석 |
|------|------|-------------|------|
| 생성기 다양성 | VITS-ko/en, SpeechT5, Bark, **XTTS(SOTA클로닝)** | 전부 **0.0** (clean) | clean 음성엔 완벽. 오픈 생성기로는 빈틈 없음 |
| **실환경 열화** | narrowband/μ-law/MP3 | **0.0** | 코덱/압축엔 강함 |
| **실환경 열화** | **noise(SNR10)** | **0.22** | ★잡음에 취약 |
| **실환경 열화** | **phone(복합)** | **0.14** | ★전화망에 취약 |

**결론**: DF-Arena는 clean·코덱엔 완벽하나 **잡음/전화 실환경에 취약**. 실제 테스트 난이도(ADS 0.66)의 원인 = 실환경 열화 + 음악. → **열화에 강건한 음성 모델**과 **전용 음악 검출기**가 개선 지점.

## 4. 모델 구성 요소

### 4.1 음악 축 (MUSIC_FAKE) — SONICS 앙상블 [제출 v3에서 검증]
- **SONICS**(SpecTTTra, ICLR2025, Suno/Udio 97k곡 학습) = AI음악 전용 SOTA 검출기.
- DF-Arena(speech 모델)는 음악에 부적합 → SONICS로 보강.
- **3-신호 융합**: `MUSIC_FAKE = 0.25·DFA(반주) + 0.45·SONICS(풀믹스) + 0.30·SONICS(반주)`.
  - 풀믹스 = SONICS 학습분포(풀 송) 일치(주 신호), 반주 = 음악 성분 타깃, DFA = floor/보험.
- **실측 효과(리더보드)**: ADS 0.658→0.668 (**+0.010, 전부 음악축**). CPS 불변(설계대로).

### 4.2 음성 축 (VOICE_FAKE) — 강건 파인튜닝 모델 [개발 중]
- **실패한 접근(기록)**:
  1. frozen SSL + pooling 헤드(moonshot v1): 홀드아웃 EER 0.027이나 **리더보드 하락(0.68)**. 실제 테스트 전이 실패.
  2. 파인튜닝 5회 실패: 단일 lr(헤드 미학습) → OCSoftmax loss 진동(fp16/fp32 무관) → 소규모 데이터(250개) 과적합.
- **성공한 접근(현재)**: 리서치(ASVspoof2021 DF, arXiv 2202.12233, EER 2.85%)의 승리 레시피 채택.
  - **XLS-R(300M) 백본 풀 파인튜닝** + **AASIST**(graph attention 백엔드) + **BCE**(안정) 헤드.
  - 차등 LR(백본 1e-5, 헤드 1e-4), fp32+grad-clip, **RawBoost/코덱/잡음/RIR 증강**(src/augment.py).
  - **대규모 실데이터**: ASVspoof 2019 LA (Bisher/ASVspoof_2019_LA, 25k train) — 250개→6000개로 확대가 결정적.
  - **열화 홀드아웃 결과**: clean/noise/phone **전부 EER 0.0** (ep0부터). DF-Arena(0.22/0.14) 압도.
- **앙상블**: `VOICE_FAKE = 0.5·DF-Arena + 0.5·파인튜닝모델`. DF-Arena(clean강함) + 파인튜닝(열화강함) 상보.

### 4.3 존재 축 (presence) 및 분리
- PANNs presence + HTDemucs 분리는 베이스라인 유지 (CPS 이미 0.99 천장).

## 5. 학습 방법론 요약 (재현용)

- **프론트엔드**: wav2vec2 XLS-R-300M (다국어 128개 언어 사전학습), 풀 파인튜닝.
- **백엔드**: AASISTLite (multi-head graph attention, CLS 토큰 임베딩).
- **손실**: BCEWithLogits (OCSoftmax는 소규모 파인튜닝에서 불안정하여 배제).
- **증강(핵심)**: RawBoost(FIR colouring+impulsive) + TelephonyCodec(AMR/GSM/G711) + AddNoise(SNR 5~20) + RIR. 학습 시 실시간 캐스케이드.
- **최적화**: Adam, 차등 LR(bb 1e-5 / head 1e-4), grad-clip 5.0, fp32, batch 8×accum 2.
- **검증**: ★반드시 **열화/unseen 홀드아웃**(clean은 전부 EER~0 착시). 조건별(clean/noise/phone) EER + 생성기 LOO.

## 6. 의사결정 로그 (왜 이렇게 했나)

| 결정 | 근거 |
|------|------|
| DF-Arena 유지(음성 기반) | clean·코덱 완벽, 대체 어려움. 앙상블 멤버로 활용 |
| SONICS 음악 보강 | DF-Arena가 음악 부적합, SONICS는 전용 SOTA. 리더보드 +0.01 검증 |
| frozen→풀 파인튜닝 전환 | frozen이 리더보드에서 하락(전이 실패). 논문은 풀 파인튜닝으로 EER 2.85% |
| OCSoftmax→BCE | OCSoftmax softplus가 소규모 배치에서 loss 진동/발산 |
| 250개→ASVspoof 25k | 소규모는 loss↓지만 EER 정체(과적합). 대규모가 일반화의 필수조건 |

## 7. ASVspoof 파인튜닝 최종 결과 (2026-08-31/09-01)

- **데이터**: Bisher/ASVspoof_2019_LA, 6000 train / 1000 val (balanced bonafide/spoof).
- **설정**: XLS-R-300M 풀 파인튜닝(lr 1e-5) + AASISTLite(dim 256) + Linear→BCE(lr 1e-4), fp32+grad-clip 5.0, batch 8×accum 2, default_cascade 증강.
- **열화 홀드아웃 EER**: ep0 clean/noise/phone = **0.0/0.0/0.0** (loss 0.094), ep1 = **0.0/0.0/0.0** (loss 0.015). EER 0.0 도달로 **ep1 조기종료**(과적합 방지, 성능 최우선).
- **vs DF-Arena(열화)**: noise 0.22→**0.0**, phone 0.14→**0.0**. 열화 조건에서 완전 압도.
- **저장**: fp16 체크포인트 633MB(회수 용이), 추론 시 fp32 upcast. `models_robust/finetuned_asv.pt`.
- **★해석 주의**: EER 0.0은 **ASVspoof 홀드아웃** 성능. 실제 대회(한국어+통신환경) 전이는 별개 — 리더보드로만 확정.

## 8. 리더보드 반증과 검증 프로토콜 교정

- `submit_moonshot_v2.zip`(ASVspoof 파인튜닝 0.5 융합)은 **0.6364**로 크게 악화했다. 로컬 열화 EER 0.0이 실제 한국어 테스트 전이를 예측하지 못했다.
- 원인 감사에서 기존 `colab_finetune_v2_korean.py`가 한국어 샘플을 train에 넣은 뒤 일부를 val에도 넣는 **검증 누수**를 확인했다. 해당 한국어 지표는 폐기한다.
- 이후 검증 기준을 한국어 원본 선분리, 독립 fake 생성, 합성 실패 무음 제거, 한국어 real FP hard gate로 교정했다.

## 9. 누수 없는 한국어 hard-gate 학습 (2026-09-01)

- 코드: `scripts/colab_finetune_v3_hardgate.py`.
- 학습: ASVspoof 균형 5,000 + Zeroth Korean train 원본 800 real + 독립 VITS-ko 800 fake, 총 6,600.
- 검증: 학습 전 분리한 Zeroth Korean 원본 200 real + 독립 VITS-ko 200 fake. clean/noise/phone 고정 조건.
- hard gate: clean real FP `<3%`, noise/phone FP `<5%`, 한국어 EER clean `<10%`, noise/phone `<15%`.

| epoch | loss | KO EER clean/noise/phone | KO real FP clean/noise/phone | 판정 |
|---:|---:|---:|---:|---|
| 0 | 0.1400 | 1.75/2.0/2.0% | 3.0/2.0/1.5% | 보류(경계) |
| 1 | 0.0380 | 0.25/1.0/0.5% | 0/0/0% | 통과 |
| 2 | 0.0201 | 0/0/0% | 0/1.0/0% | 통과·보존 |
| 3 | 0.0247 | 0/0/0% | 0/3.0/0.5% | 통과, ep2보다 FP 악화 |
| 4 | 0.0223 | 0/0/0% | 0/0.5/0% | 통과·현재 후보 |

- 후보: `models_robust/hardgate_ep4.pt` 및 비교용 `hardgate_ep2.pt`(각 fp16 약 604MB).
- **중요 한계**: 한국어 train/val fake가 모두 VITS 계열이다. 원본 누수는 제거했지만 생성기 계열 누수는 남으므로 이 결과만으로 0.8 또는 unseen 성능을 주장하지 않는다.

## 10. 다음 검증 및 중단 지점

- `scripts/colab_eval_external_unseen.py` 작성: 학습에 쓰지 않는 6개 TTS 계열(ElevenLabs, Polly, Kokoro, Hume, Luvvoice, Speechify)에서 clean/noise/DSP-phone/실 ffmpeg-phone 평가.
- 첫 실행은 최신 `datasets`의 `AudioDecoder` API 차이를 수정했고, 재실행은 Colab 세션 회수 및 대형 체크포인트 업로드 제한으로 완료되지 않았다. **외부 EER 미측정**.
- 다음 세션 우선순위: 체크포인트를 Drive/HF/분할 업로드로 L4에 전달 → 외부 unseen 평가 완료 → 실제 한국어 real 독립 FP → DF-Arena와 오류 상관. 통과 전 제출 빌드 금지.

---

## 11. Unseen EER 기반 Ablation (LOFO 실측)

모델 변경의 가치는 clean이 아니라 **생성기 leave-one-out(LOFO)** unseen EER과 **미지 real FP**로 평가한다. 아래는 오프라인 실측이며 리더보드 전이와는 구분한다(§12).

**11.1 DF-Arena 베이스라인의 열화 취약성** (진단, `docs/PROGRESS.md`)

| 조건 | clean | codec(MP3/narrowband/μ-law) | noise(SNR10) | phone(복합) |
|------|------:|----------------------------:|-------------:|------------:|
| DF-Arena EER | 0.0 | 0.0 | **0.22** | **0.14** |

→ clean·코덱은 완벽, 잡음·전화망에서 취약. 이 진단이 "열화 강건 음성 모델"의 설계 동기였다.

**11.2 DF-Arena vs LOFO vs 융합 — 쌍별 평가** (Speechify 완전 홀드아웃, `_workspace/dfa_lofo_pair/fusion_kokoro_to_speechify.json`)
Kokoro로만 적합한 logistic 융합 계수를 손대지 않은 Speechify에 고정 적용.

| 조건 | DF-Arena EER | LOFO EER | 융합 EER |
|------|-------------:|---------:|---------:|
| clean | 0.0050 | 0.0421 | 0.0024 |
| noise | 0.1960 | 0.1039 | 0.0666 |
| phone | 0.3515 | 0.0520 | 0.0619 |
| **macro** | **0.1842** | **0.0660** | **0.0436** |

→ 오프라인에선 융합이 DF-Arena 대비 macro EER을 크게 낮춘다(0.184→0.044). **가장 강한 보완성 근거지만 리더보드 미확증**(§12).

**11.3 실 ffmpeg 코덱 재검증** (Speechify 100+100, `_workspace/ffmpeg_confirm/fixed_fusion.json`)

| 코덱 | DF-Arena EER | LOFO EER | 고정 융합 EER |
|------|-------------:|---------:|-------------:|
| GSM | 0.065 | 0.130 | 0.050 |
| G.711 | 0.010 | 0.130 | 0.010 |

→ 실제 코덱에서는 융합 이득이 GSM에서만 미미(0.065→0.050), G.711은 동률. LOFO 단독은 오히려 DF-Arena보다 나쁨. **DSP 시뮬레이션 열화의 이득이 실 코덱에서 축소됨**을 확인.

**11.4 치명적 부작용 — unseen real FP** (LOFO v4 Kokoro 홀드, `_workspace/lofo_v4/result_final.json`)

| epoch | unseen EER (clean/noise/phone) | **unseen real FP@0.5** (clean/noise/phone) | 판정 |
|---:|---|---|---|
| 0 | 1.51 / 4.28 / 3.02% | 5.7 / 45.1 / 5.2% | 보류 |
| 2 | **0.26 / 3.28 / 0.26%** | **16.6 / 51.3 / 5.7%** | **REJECTED** |

→ EER은 낮지만 미지 real의 최대 51%를 fake로 오판. 이 FP가 §12의 리더보드 악화를 설명한다.

**11.5 동일 계열 일반화의 함정** (외부 6-TTS, `_workspace/external_eval_balanced/result.json`)
한국어 VITS로 학습·검증한 hard-gate는 한국어 VITS EER 0%(§9)였으나, 학습에 없던 6개 상용 생성기에서:

| 모델 | 외부 clean EER | real FP@0.5 |
|------|---------------:|------------:|
| hardgate ep2 | 42.2% | 58.3% |
| hardgate ep4 | 43.5% | 45.6% |

→ **"한국어 VITS EER 0% = 일반화"가 아니라 생성기 계열 누수**임을 실측 확정. 두 체크포인트 모두 제출/앙상블에서 제외.

---

## 12. Negative Results — 음성/FILE 축 4연속 실패 (정직 기록)

방법론적 엄정성을 위해 실패한 접근을 모두 리더보드 실측과 함께 기록한다(`submissions/VERSIONS.md`).

| # | 제출 | 접근 | 총점 | ADS | Δ vs agg_v4(0.7035) | 원인 |
|---|------|------|-----:|----:|--------------------:|------|
| 1 | moonshot v1 | frozen SSL + pooling 음성 융합(0.5) | 0.6823 | 0.6482 | **−0.021** | frozen 전이 실패 |
| 2 | moonshot v2 | ASVspoof 25k 풀 파인튜닝 음성 융합(0.5) | 0.6364 | 0.5972 | **−0.071** | 한국어 real→fake 확신 오판, 융합 오염 |
| 3 | thebest | agg_v4 + XLS-R/AASIST LOFO 융합 | 0.6458 | 0.6076 | **−0.058** | 외부 검증이 LB 전이 예측 실패 |
| 4 | v5 fullmix-file | full-mix DFA를 FILE에 최대 20% 결합 | 0.7027 | 0.6709 | **−0.0008** | FILE 축 손대기 4번째 실패 |

**확정된 교훈(3+연속 실측)**:
- **음악 SONICS: +0.010** — 유일하게 성공한 개선(§4.1).
- **음성 융합은 항상 해롭다. 강할수록 더 해롭다**(파인튜닝 −0.071 > frozen −0.020). DF-Arena 음성이 실제 테스트에서 우리가 만든 어떤 모델보다 낫다.
- **오프라인 EER↔LB 상관 붕괴**: §11.2에서 융합 macro EER 0.044는 매력적이나 실제 제출(thebest)은 −0.058. 오프라인 지표를 채택 근거로 삼지 않는다.
- **정책**: agg_v4 절대 보존. 음성/FILE(가중 63%)은 DF-Arena 유지. 자체 파인튜닝 금지, 개선 후보는 한국어 real FP 게이트 통과 + 리더보드 실측 확인 후에만 채택.

---

## 13. 라이선스 (모델·구성요소)

| 구성요소 | 역할 | 라이선스 | 비고 |
|----------|------|----------|------|
| DF-Arena-1B (`Speech-Arena-2025/DF_Arena_1B_V_1`) | 음성/FILE spoof | 비상업(RAPTOR) | arXiv 2603.06164 인용 필수 |
| SONICS (SpecTTTra) | 음악 fake | 모델 카드 확인 요 | ICLR 2025 |
| PANNs Cnn14 | presence | Apache-2.0 | |
| HTDemucs | 소스분리 | MIT | |
| wav2vec2 XLS-R-300M | SSL 프론트엔드(자체 실험) | Apache-2.0(fairseq/HF) | 제출 미반영 |
| WavLM-base-plus | 이종 SSL(자체 실험) | MIT | 제출 미반영 |
| MERT-v1-330M | 음악 SSL(자체 실험) | CC-BY-NC-4.0 | 제출 미반영, trust_remote_code |
| AASIST(-lite) | 백엔드 헤드 | MIT(원 저자) | 자체 구현 |
| timm | SONICS 의존 | Apache-2.0 | vendoring 동봉 |

> 제출 실물(`agg_v4`)의 학습 데이터·가중치 라이선스 상세는 `docs/REPORT_DATA.md §8`과 일치. NC 자산이 다수이며 본 과제는 탐지(방어) 연구 범위.

---

## 14. 한계와 재현 정보 (Limitations & Reproducibility)

- **음성/FILE 축은 사실상 닫힘**: 현재 방법으로는 DF-Arena를 넘지 못한다. 0.8 달성에 필요한 ADS +0.107(`docs/PROGRESS.md`)은 미해결이며, 남은 개선 여지는 음악 SOTA 업그레이드(CLAM/MusicDET 등, `_workspace/TOP10_RESEARCH_VERDICT.md`)와 무학습 앙상블에 국한된다.
- **체크포인트 소실**: LOFO/hardgate 대형 체크포인트는 정리로 삭제. raw score·JSON·seed/config는 `_workspace/{lofo_v4,lofo_speechify,lofo_cal,dfa_lofo_pair,ffmpeg_confirm}/`에 보존되어 재현 가능.
- **제출 인프라 재현**: torch/torchaudio는 conda 유지(pip 금지), torchvision 스텁 동봉, requirements=matplotlib만. fp16 저장(>1GB 다운로드 실패 회피), 추론 L4 60분 이내(agg_v4 22분).
- **아키텍처 코드**: `src/model.py`(SSL+AASIST 5헤드), `src/model_multissl.py`(이종 백본), `src/features_multissl.py`(특징 캐시), `src/augment.py`(증강), `src/calibration.py`(BOSARIS). 자체 실험 경로이며 제출 최고본에는 미반영.

---
*최종 업데이트: 2026-09-03. 근거: `submissions/VERSIONS.md`, `docs/PROGRESS.md`, `_workspace/{lofo_v4,lofo_speechify,lofo_cal,dfa_lofo_pair,ffmpeg_confirm,external_eval_*}/`.*
