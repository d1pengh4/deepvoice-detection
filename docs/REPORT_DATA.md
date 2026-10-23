# 학습데이터 구성 보고서 — 딥보이스 범죄 대응 AI 탐지 (Dacon 236749)

> 2차 평가 제출용. 대회는 학습셋을 제공하지 않으므로 **데이터를 어떻게 구성했는가**가 곧 평가 대상이다.
> 본 보고서는 Datasheets-for-Datasets(Gebru et al., 2021)의 축(수집 동기·구성·수집 과정·전처리·편향·용도·라이선스·유지관리)을 따른다.
> 모든 수치는 실측 로그(`_workspace/**/result.json`, `submissions/VERSIONS.md`, `docs/PROGRESS.md`)에서만 인용하며, 추정치는 명시한다.
> 함께 볼 것: `docs/REPORT_MODEL.md`(모델 개발 보고서), `docs/DATA_PLAN.md`(파이프라인 설계).

---

## 0. 요약 (Executive Summary) — 정직한 자기평가

- **대회 구조**: 학습셋 미제공. 참가자가 real/fake 코퍼스를 직접 구성한다. 테스트셋은 1,200개, 4초~1분, 16kHz, MP3/WAV/FLAC, "실제 통신 환경 변형"(전화망·압축·잡음), 음성/음악/혼합 혼재. 라벨은 5-출력(FILE/VOICE/MUSIC_FAKE + VOICE/MUSIC_PRESENT).
- **본 프로젝트의 데이터 자산은 두 트랙으로 나뉜다.**
  1. **트랙 1 — 제출에 실제 반영된 자산**: 사전학습 검출기(DF-Arena-1B, SONICS)를 재활용하고, 우리가 자체 구성한 학습 코퍼스는 **최종 제출본(`agg_v4`)에 포함하지 않았다.** 이는 실패가 아니라 **실측에 근거한 의도적 결정**이다(아래 §2, §9).
  2. **트랙 2 — 자체 구성 코퍼스(R&D·진단용)**: 매칭 페어 재합성 + ASVspoof 2019 LA + 한국어 real/fake + 외부 상용 TTS 홀드아웃. 이 코퍼스는 **어느 축을 건드려야 하고(음악) 어느 축을 건드리면 안 되는지(음성/FILE)를 실측으로 규명한 진단 도구**로서 결정적 가치를 냈다.
- **핵심 교훈(정직)**: 자체 구성한 한국어/외부 fake로 파인튜닝한 음성 모델을 리더보드에 융합했을 때 **4연속 악화**했다(§9, `submissions/VERSIONS.md`). 오프라인 unseen EER이 낮아도(예: 한국어 VITS EER 0%) 리더보드 전이가 실패했고, 지배적 실패 양상은 **미지(unseen) real에 대한 오탐(false positive) 폭증**이었다(LOFO v4 unseen real FP 16.6~75.1%, §7). 데이터 구성 보고서로서 이 반증 자체가 방법론적 엄정성의 근거다.

---

## 1. 수집 동기 (Motivation)

대회 테스트가 "실제 통신 환경"(전화/압축/잡음) + **미지 생성기(unseen)** 로 채점되고 학습셋을 주지 않는다는 두 제약에서 네 가지 설계 원칙을 도출했다.

1. **편향 제거 우선**: fake와 real이 채널·화자·내용·길이·언어에서 매칭되어야 모델이 "생성 아티팩트"만 학습한다. 매칭이 깨지면 모델은 채널/화자/무음 같은 지름길(shortcut)을 학습해 unseen에서 붕괴한다.
2. **생성기 계열 다양성 > 규모**: 같은 생성기를 10배 늘리는 것보다 새 계열 1개 추가가 unseen 일반화에 더 기여한다. TTS/VC/뉴럴코덱/보코더/AI음악을 계열별로 확보한다.
3. **실환경 열화 정합**: clean 데이터에 전화망 코덱/잡음/RIR/RawBoost를 학습 시 주입해 테스트 조건(전화망 8kHz, AMR/GSM/G.711)을 모사한다.
4. **정직한 검증**: clean 홀드아웃은 EER~0 착시를 낳으므로(반복 확인된 함정) **열화 조건 + 생성기 leave-one-out(LOFO)** 에서만 성능을 측정한다.

---

## 2. 구성 (Composition) — 데이터 자산 개관

### 2.1 트랙 1 — 사전학습 검출기(제출 반영)
자체 학습 코퍼스가 리더보드에 전이되지 않음을 확인한 뒤(§9), 최종 제출본은 사전학습 모델의 판별력에 의존한다. 이들은 **각자의 대규모 학습셋**을 이미 내장한다.

| 자산 | 역할 | 내장 학습 도메인 | 라이선스 |
|------|------|------------------|----------|
| DF-Arena-1B (`Speech-Arena-2025/DF_Arena_1B_V_1`) | VOICE/FILE spoof 판별(베이스라인) | ASVspoof·CodecFake·DFADD·CtrSVDD·SpoofCeleb·MLAAD·EnvSDD | 비상업(RAPTOR, arXiv 2603.06164 인용 필요) |
| SONICS (SpecTTTra, ICLR 2025) | MUSIC_FAKE 전용 검출 | Suno/Udio 97k 곡 | 모델 카드 확인 요(§8 리스크) |
| PANNs Cnn14 / HTDemucs | presence + 소스분리 | AudioSet / MUSDB 등 | Apache-2.0 / MIT |

> DF-Arena는 **AI 음악(Suno/MusicGen)을 학습하지 않았다.** 이것이 우리가 SONICS를 음악 축(ADS의 27%)에 보강한 근거이며, 리더보드에서 검증된 유일한 개선이다(ADS +0.010, §9).

### 2.2 트랙 2 — 자체 구성 코퍼스 (R&D·진단)
아래는 우리가 파이프라인(`src/data/`)으로 직접 생성/수집한 데이터다. 진단·LOFO 검증·파인튜닝 실험에 쓰였고, 최종 제출에는 반영하지 않았다.

**Real(bonafide) 소스**

| 출처 | 언어 | 역할 | 라이선스 | 근거 |
|------|------|------|----------|------|
| `google/fleurs` (ko_kr) | 한국어 | real 음성 + TTS 대본 | CC-BY-4.0 | 초기 종단 학습 |
| `Bingsu/zeroth-korean` | 한국어 | 한국어 real(누수 없는 hard-gate) | CC-BY-4.0 | PROGRESS 2026-09-01 |
| `librispeech_asr_dummy` | 영어 | real 음성 + 대본 | CC-BY-4.0 | 재합성 페어 |
| ASVspoof 2019 LA — bonafide (`Bisher/ASVspoof_2019_LA`) | 영어 | bonafide 대량 | ODC (Open Data Commons) | 파인튜닝 |
| `sanchit-gandhi/gtzan` | — | real 음악(negative) | 연구용(학술) | 음악 축 |

**Fake(spoof) 생성기 — 계열 다양성 (실행 확인)**

| 생성기 | 계열 | 모델 ID / 방식 | 언어 | 실행 상태 | 용도 |
|--------|------|----------------|------|-----------|------|
| VITS / MMS-TTS | TTS(비자기회귀) | `facebook/mms-tts-{kor,eng,...}` | ko/en/다국어 | ✅ 실행 | 매칭페어 학습 |
| SpeechT5 + HiFi-GAN | TTS(seq2seq+보코더) | `microsoft/speecht5_tts` + `speecht5_hifigan` | en | ✅ 실행 | 계열 다양성 |
| Bark | TTS(자기회귀 GPT-codec) | `suno/bark-small` | multi | ✅ 실행(느림, 배치 축소) | 이질 아티팩트 |
| XTTS-v2 | VC/클로닝 | `tts_models/multilingual/multi-dataset/xtts_v2` | multi | ⚠️ shim 필요, 진단 한정 | SOTA 클로닝 진단 |
| EnCodec 재합성 | 뉴럴코덱(RVQ) | `facebook/encodec_24khz` | — | ✅ 실행(14x 실시간, T4) | 매칭페어(최고 ROI) |
| DAC 재합성 | 뉴럴코덱 | Descript Audio Codec | — | ⚙️ 옵션(선택 의존성) | 계열 확대 |
| Griffin-Lim 재합성 | 보코더(위상복원) | librosa | — | ✅ 실행(CPU 병목) | LOFO 홀드아웃 |
| MusicGen | AI 음악 | `facebook/musicgen-small` | — | ✅ 실행(배치≤4) | 음악 fake |

**외부 상용 TTS — 평가 전용 홀드아웃(학습 미사용)**
데이터셋 `garystafford/deepfake-audio-detection`에서 6개 상용 생성기(**ElevenLabs, Amazon Polly, Kokoro, Hume, Luvvoice, Speechify**)를 확보해 **진짜 unseen 일반화 측정 전용**으로 예약했다(생성기당 60개 균형, real 360/fake 360; 근거 `_workspace/external_eval_balanced/result.json`). 이 홀드아웃이 자체 학습의 과적합을 드러냈다(§7).

---

## 3. 수집·생성 과정 (Collection & Generation Process)

- **매칭 페어 재합성이 최고 ROI**: real 발화를 EnCodec/Griffin-Lim으로 왕복 재합성하면 **길이·화자·내용이 동일**하고 오직 생성 아티팩트만 다른 페어가 나온다(검증: 길이 동일·상관 0.84·아티팩트 존재, T4 14x 실시간, `docs/PROGRESS.md` 세션2). 이것이 채널·화자 편향을 원천 차단한다.
- **격리 실행**: 각 생성기는 transformers-native 경로로 구성해 의존성 충돌을 피했다(coqui/audiocraft 없이 plain Colab 스택에서 동작; `src/data/tts_gen.py`, `music_gen.py`). 산출물은 `data/generated/<generator>/`에 저장하고 메타(생성기·파라미터·원본 id·시드)를 manifest에 기록한다.
- **프로그램 합성 믹싱**: real/fake 음성 × real/fake 음악을 프로그램적으로 믹싱해 5-출력 라벨을 자동 생성한다(`src/data/mix.py`의 `label_row`, 8개 구성 케이스). presence 라벨(VOICE_PRESENT/MUSIC_PRESENT)은 성분 존재 여부로 결정론적으로 부여된다.
- **재현성**: 시드 고정(예: 한국어 분할 seed 236749), 생성기 버전·설정 기록, result.json 폴링으로 세션 끊김에 견고한 워크플로 확립.

---

## 4. 전처리·라벨링 (Preprocessing & Labeling)

- **무음/합성 실패 제거**: 합성 실패 또는 RMS `< 1e-4`인 무음 결과는 fake에서 제외한다(`src/data/tts_gen.py`). 추론 파이프라인도 RMS `< 1e-5`를 무음으로 게이팅한다(`src/infer.py`). 이는 "무음=fake" 지름길을 차단하는 편향 제거 조치다.
- **5-출력 라벨 스키마**(canonical, `src/dataset.py`가 로드):
  ```
  path, label, has_voice, has_music, voice_fake, music_fake,
  source, generator, orig_id, lang, sr, dur, codec, split, notes
  ```
  - `voice_fake`/`music_fake`는 해당 성분이 **존재할 때만** 정의되며(else 마스킹), dataset이 `voice_fake_mask`/`music_fake_mask`로 손실에서 마스크한다.
  - 구 스키마(`docs/DATA_PLAN.md §7`의 11열)는 성분 라벨이 없어 dataset이 `COMPONENT_DEFAULTS`(speech-only real/fake)로 하위호환 로드한다. **DATA_PLAN §7을 위 15열로 갱신 권장**(manifest 관리 액션).

---

## 5. 편향 감사 (Bias Audit) — 수치

모델이 "생성 여부"가 아니라 "채널/화자/길이/언어/무음"을 학습하는 지름길을 정량적으로 차단했는지 점검한다.

| 편향 축 | 위험 | 제거 조치 | 실측/설정 |
|---------|------|-----------|-----------|
| **무음 shortcut** | 무음=fake 오학습 | RMS 임계 제거 | 합성측 `<1e-4`, 추론측 `<1e-5` 게이팅. hard-gate 코퍼스 생성 성공률 100%(무음 배제 후) |
| **화자/내용** | 화자·문장으로 판별 | 매칭 페어(동일 원본→재합성) | EnCodec 페어 상관 0.84, 길이 동일 |
| **채널/코덱** | 코덱 유무로 판별 | real·fake에 **동일 증강 대칭 적용** | `hard_cascade`가 라벨 무관 동일 적용(bias-free 계약, `src/augment.py`) |
| **길이** | 길이 분포 차이 | 매칭 페어로 길이 보존 + 크롭/패드 | dataset `crop_or_pad` 균일화 |
| **언어** | 언어로 판별 | 한국어 real→한국어 fake(VITS-ko) 동일 언어 페어 | hard-gate: ko real 800 ↔ ko fake 800 |
| **검증 누수** | train/val 원본 중복 → clean EER~0 착시 | 원본 **선분리 후** 각 split에서 독립 생성 | Zeroth 1,000 → seed 236749 → **train 800 / val 200 분리 후** fake 생성 |

**누수 감사 사건(중요, 정직 기록)**: 초기 `colab_finetune_v2_korean.py`는 한국어 샘플을 train에 넣은 뒤 일부를 val에도 넣는 **검증 누수**가 있었다. 이로 인한 한국어/열화 EER 0.0은 전량 폐기했고, 이후 원본 선분리 프로토콜로 교정했다(`docs/PROGRESS.md`, `submissions/VERSIONS.md` moonshot v2 감사).

---

## 6. 데이터 통계 (실측 카운트)

아래는 실제 실행 로그(`_workspace/**/result.json`)에서 확인되는 구성 카운트다. (로컬 `data/generated/`·`data/manifest.csv`는 대용량 정리 과정에서 삭제되었고, 재현 가능한 seed/config와 raw score는 `_workspace/`에 보존된다.)

**누수 없는 hard-gate 학습 코퍼스** (근거 `_workspace/lofo_v4/result_final.json` `counts`, `docs/PROGRESS.md`)

| 구성 | real | fake | 계 | 비고 |
|------|-----:|-----:|----:|------|
| ASVspoof 2019 LA (균형) | 2,500 | 2,500 | 5,000 | 영어 대량 |
| 한국어(Zeroth train) | 800 | 800 | 1,600 | fake=VITS-ko 독립 생성 |
| **학습 합계** | | | **6,600** | |
| 한국어 검증(학습 미사용) | 200 | 200 | 400 | source-disjoint |

**LOFO v4 학습 구성** (Kokoro 완전 홀드아웃; `_workspace/lofo_v4/result_final.json`)
- train 9,600 (external_repeat 3), 학습 계열 = {elevenlabs, hume, luvvoice, polly, speechify}, Kokoro 전량 홀드아웃.
- 외부 real도 **영상/source 그룹 기준** train/val 분리(real_train_groups 12, real_val_groups 2) — real 화자 누수 차단.

**외부 unseen 균형 평가셋** (`_workspace/external_eval_balanced/result.json`)
- real 360 / fake 360, 6개 상용 생성기 각 60개.

---

## 7. 검증 프로토콜과 unseen 실측 (Splits & Results)

**프로토콜**
- **열화 홀드아웃**: 학습 제외 클립을 clean / noise(SNR10) / phone(전화망) 조건으로 채점.
- **생성기 LOFO**: 한 생성기 계열을 통째로 홀드아웃(Kokoro, Speechify, Griffin-Lim 등)해 나머지로 학습 후 unseen 채점.
- **★clean 홀드아웃 단독 금지**: 전부 EER~0 착시.

**실측 결과 (오프라인 EER, %)**

| 실험 | 조건 | unseen EER | unseen real FP@0.5 | 판정 | 근거 |
|------|------|-----------:|-------------------:|------|------|
| LOFO v4 (Kokoro 홀드) ep0 | clean/noise/phone | 1.51 / 4.28 / 3.02 | 5.7 / 45.1 / 5.2 | 보류 | `lofo_v4/result_final.json` |
| LOFO v4 (Kokoro 홀드) ep2 | clean/noise/phone | **0.26 / 3.28 / 0.26** | **16.6 / 51.3 / 5.7** | **REJECTED** | 동상 |
| LOFO Speechify ep0 | clean/noise/phone | 4.21 / 10.65 / 5.20 | 24.4 / 80.3 / 31.6 | REJECTED | `lofo_speechify/result.json` |
| **외부 6-TTS(hardgate ep4)** | clean | **43.5** | **45.6** | **탈락** | `external_eval_balanced` |
| 외부 6-TTS(hardgate ep4) | clean/noise/DSP폰/ffmpeg폰 | 39.0 / 38.5 / 41.5 / 29.5 | — | 탈락 | `external_eval_ep4` |

**핵심 발견(정직)**:
1. **unseen fake EER은 낮출 수 있으나 unseen real FP가 폭증한다.** LOFO v4 ep2는 unseen fake를 거의 완벽히(0.26%) 잡지만 **미지 real의 16.6~51.3%를 fake로 오판**한다. 리더보드에서 음성 융합이 악화한 직접 원인이 이 오탐이다(§9).
2. **동일 계열 일반화 ≠ unseen 일반화.** 한국어 VITS로 학습·검증한 hard-gate는 한국어 VITS EER 0%였으나(`docs/REPORT_MODEL.md §9`), **다른 6개 상용 생성기에서는 EER 43.5%**로 붕괴했다. 이는 "생성기 불변 일반화"가 아니라 **생성기 계열 누수**였음을 실측 확정한다.
3. **보완성(complementarity)은 존재하나 미검증**: DF-Arena와 우리 LOFO 모델의 쌍별 평가에서 macro EER이 DF-Arena 18.4% → 융합 4.4%로 개선됐다(`_workspace/dfa_lofo_pair/`). 그러나 이 쌍별 개선은 실제 대회 코덱·분포·리더보드에서 확증되지 않았고, 실 ffmpeg 코덱에서는 융합이 GSM 5.0%/G.711 1.0%로 DF-Arena 단독(6.5%/1.0%)을 유의하게 넘지 못했다(`_workspace/ffmpeg_confirm/`).

---

## 8. 라이선스 (License Table)

| 자산 | 유형 | 라이선스 | 상업 이용 | 비고 |
|------|------|----------|-----------|------|
| google/fleurs | real 음성 | CC-BY-4.0 | 가능 | 출처 표기 |
| Bingsu/zeroth-korean | real 음성 | CC-BY-4.0 | 가능 | 한국어 |
| librispeech (dummy) | real 음성 | CC-BY-4.0 | 가능 | 영어 |
| ASVspoof 2019 LA | real+fake | ODC-By | 조건부 | 인용 필요 |
| GTZAN | real 음악 | 학술/연구용 | 제한 | 정식 라이선스 부재 — **리스크** |
| MMS-TTS (facebook) | 생성기 | CC-BY-NC-4.0 | **불가(NC)** | 생성물=파생 아티팩트, 연구·탐지 목적 |
| SpeechT5 / HiFi-GAN | 생성기 | MIT | 가능 | |
| Bark (suno) | 생성기 | MIT | 가능 | |
| XTTS-v2 (coqui) | 생성기 | Coqui Public Model License | **불가(NC)** | 진단 한정 |
| EnCodec / MusicGen | 생성기 | 코드 MIT / 가중치 CC-BY-NC-4.0 | **불가(NC)** | 재합성·음악 fake |
| garystafford/deepfake-audio-detection | 외부 eval | HF 카드 확인 요 | 미확인 | 평가 전용 — **검증 필요** |
| DF-Arena-1B (RAPTOR) | 검출기 | 비상업 | 불가 | arXiv 2603.06164 인용 |
| SONICS | 검출기 | 모델 카드 확인 요 | 미확인 | **검증 필요** |
| PANNs / HTDemucs | 검출기·분리 | Apache-2.0 / MIT | 가능 | |

> **정직한 리스크 명시**: 다수 생성기/검출기 가중치가 비상업(NC) 또는 라이선스 미확인이다. 본 과제는 딥페이크 **탐지(방어)** 연구 목적이며 생성물을 배포하지 않는다. 상업 배포 시 NC 자산(MMS-TTS, MusicGen, XTTS, DF-Arena, SONICS)은 대체가 필요하다. §11에 미확인 항목을 갭으로 등록한다.

---

## 9. 리더보드 전이 실측 — 데이터 구성 관점의 반증 (Negative Results)

데이터 구성의 성패는 리더보드로만 확정된다. 아래는 자체 구성 데이터가 최종 점수에 어떻게 반영(또는 미반영)됐는지의 실측이다(`submissions/VERSIONS.md`, `_workspace/TOP10_RESEARCH_VERDICT.md`).

| 제출 | 데이터 개입 | 총점 | ADS | Δ vs 최고 | 결론 |
|------|------------|-----:|----:|----------:|------|
| baseline | 없음(사전학습) | 0.6909 | 0.6578 | 기준 | 기준선 |
| stable v3 | **SONICS 음악 보강** | 0.7004 | 0.6683 | +0.0075 | ✅ 음악 데이터 전략 성공 |
| **agg_v4** | v3 + 무학습 집계 | **0.7035** | **0.6717** | **최고** | ✅ 현재 최고 |
| moonshot v1 | 자체 frozen 음성모델 융합 | 0.6823 | 0.6482 | −0.021 | ❌ 전이 실패 |
| moonshot v2 | **ASVspoof 파인튜닝 음성 융합** | 0.6364 | 0.5972 | −0.071 | ❌❌ 최악 |
| thebest (LOFO) | LOFO 음성 융합 | 0.6458 | 0.6076 | −0.058 | ❌ 폐기 |
| v5 fullmix | FILE 축 재구성 | 0.7027 | 0.6709 | −0.0008 | ❌ FILE 축 4번째 실패 |

**데이터 관점 해석**:
- **성공한 유일한 데이터 전략 = 음악(AI음악 미학습 검출기의 사각지대를 SONICS로 메움). ADS +0.010.** 이는 "DF-Arena가 학습하지 않은 계열을 데이터로 보강한다"는 다양성 원칙의 직접 검증이다.
- **실패한 데이터 전략 = 음성 fake로 파인튜닝한 모델 융합(4연속).** 근본 원인은 §7의 **unseen real 오탐**: ASVspoof(영어)·한국어 VITS로 학습한 모델이 대회의 한국어 real을 fake로 확신 오판해 융합을 오염시켰다. "강한 자체 음성모델일수록 더 해롭다"는 반직관적 실측(moonshot v2가 v1보다 나쁨)이 이를 뒷받침한다.
- **방법론적 함의**: 오프라인 unseen EER과 리더보드 사이 상관이 붕괴했다. 이 프로젝트의 가장 값진 데이터 산출물은 코퍼스 자체가 아니라 **"어떤 데이터 개입이 실제로 전이되는지"를 리더보드로 판별한 감사 기록**이다.

---

## 10. 데이터 관련 의사결정 로그

| 결정 | 근거(실측) |
|------|-----------|
| 매칭 페어 재합성 우선 | 채널/화자/길이 편향 원천 차단, EnCodec 페어 상관 0.84 |
| 자체 250개 → ASVspoof 5k+ | 소규모는 loss↓지만 EER 정체(과적합), 대규모가 필수 |
| 한국어 원본 선분리 후 fake 생성 | 검증 누수(clean EER~0 착시) 사건 후 교정 |
| 외부 6-TTS를 평가 전용 예약 | 진짜 unseen 측정 → 자체 학습 과적합 폭로(EER 43.5%) |
| **자체 음성 코퍼스를 제출에서 제외** | 리더보드 4연속 악화, unseen real 오탐 |
| **음악 데이터 전략 채택** | 리더보드 유일 확증 개선(+0.010) |
| real·fake 증강 대칭 적용 | 코덱/잡음 지름길 차단(bias-free 계약) |

---

## 11. 한계와 남은 갭 (Limitations & Gaps)

- **한국어 fake 계열 편중**: 자체 한국어 fake가 VITS 단일 계열. 원본 누수는 제거했으나 **생성기 계열 누수**가 남아 이 지표만으로 unseen을 주장하지 않는다.
- **로컬 아티팩트 소실**: `data/generated/`·`data/manifest.csv` 실물이 정리로 삭제됨. 재현 seed/config·raw score는 `_workspace/`에 보존. **통계표 자동화 스크립트 `scripts/dataset_stats.py`는 미구현(TODO)** — manifest 실물 재빌드 시 정량 분포표 완성 가능.
- **라이선스 미확인 항목**: garystafford 데이터셋, SONICS 가중치의 정확한 라이선스 미확정(§8). 상업 배포 전 검증 필요.
- **NC 의존성**: 다수 핵심 자산이 비상업. 탐지 연구 범위 내 사용이며 배포 시 대체 필요.
- **오프라인↔LB 상관 부재**: 자체 데이터의 리더보드 기여는 음악 축 외에는 확증되지 않았다.

---
*최종 업데이트: 2026-09-03. 실험마다 갱신.*
