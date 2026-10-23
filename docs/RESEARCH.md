# 통합 리서치 (RESEARCH) — 착수 전 인식 정립

> 작성 2026-08-29. 5개 전문 리서치(탐지·생성·데이터·음악/성분·운영)의 통합본. 총 152개 출처.
> 원본 상세: `_workspace/01_research/{01_detection, 01_generation, 01_data, 01_music_component, 01_ops}.md`
> 대회 확정 사실: `_workspace/00_input/competition_facts.md`

---

## 0. 한 줄 요약

이 대회는 "딥보이스 이진 탐지"가 아니라 **5-출력 멀티태스크**(파일/음성/음악 위조 + 음성/음악 존재)이고, 평가는 **0.9×ADS(EER) + 0.1×CPS(AUC)**다. 실효 가중치로 보면 **파일 45% / 음악 27% / 음성 18% / 존재 10%**이며, **가장 큰 한계이득은 "AI 음악 위조 탐지"**(가중치 크고 현재 역량 바닥, speech 모델과 다른 태스크)다. 승부의 절반은 **데이터 구성(생성기 다양성 + 편향 제거)**과 **2차 서면 보고서(70점)**에서 난다.

---

## 1. 대회 현실 (기존 가정 교정)

| 항목 | 기존 STRATEGY.md 가정 | 리서치로 확인된 실제 |
|---|---|---|
| 태스크 | 단일 real/fake 이진 점수 | **5개 확률**: FILE/VOICE/MUSIC_FAKE_PROB + VOICE/MUSIC_PRESENT_PROB |
| 평가지표 | EER/AUC/F1 미상 | **0.9×ADS + 0.1×CPS** 확정 |
| ADS 내부 | — | 파일 50% / 음성 20% / **음악 30%** (각 EER) |
| CPS | — | 음성 존재 · 음악 존재 각 ROC-AUC 5%+5% |
| 음악 | 로버스트니스 부차 경로 | **독립 축, 실효 27%** — Suno/Udio류 AI 생성곡 탐지 |
| 실행 | 클라우드 학습 중심 | **오프라인 코드제출**, L4 22GB, 추론 60분/1200파일, 설치 10분 |
| 순위 | Private 리더보드 | 1차 리더보드(100%)는 통과선, **2차 서면 70점이 결정** |
| 데이터 | 직접 구성 | 동일 확인. 외부데이터·사전학습·API **허용**(라이선스 출처 명시 의무) |

**실효 가중치 (최종 점수 기여도):**

| 출력 | 산식 | 실효 | 현재 역량 | 한계이득 |
|---|---|---|---|---|
| FILE_FAKE | ADS 50%×0.9 | **45%** | 단일헤드 존재하나 미분리 | 높음(집계 설계) |
| MUSIC_FAKE | ADS 30%×0.9 | **27%** | 사실상 없음(랜덤) | **최대** |
| VOICE_FAKE | ADS 20%×0.9 | **18%** | 기존 강점 | 중(수확체감) |
| VOICE_PRESENT | CPS 50%×0.1 | **5%** | 없음 | 낮음·저비용 |
| MUSIC_PRESENT | CPS 50%×0.1 | **5%** | 없음 | 낮음·저비용 |

---

## 2. 축별 핵심 발견

### 2.1 탐지 아키텍처 (축 B) — `01_detection.md`
- **SSL 프론트엔드 + 그래프 백엔드 + one-class 헤드**가 확립된 SOTA 공식. 현재 코드(`SSLFrontend`+`AASISTLite`+`OCSoftmax`)는 방향이 정확하다 [ASVspoof5 상위, 서베이 R7].
- **단일 최강 백본은 없다** — XLS-R(다국어/DF), WavLM(아티팩트/spoof), HuBERT(In-the-Wild)가 데이터셋마다 갈림 → **이종 백본 앙상블**이 정석 [R7, R16].
- **일반화의 최대 변수 = SSL을 얼마나 여느냐.** 소량 라벨에선 **frozen이 최적**(XLS-R+SLS 7.66% EER). 절충안 **LoRA + 메타학습(MLDG)**이 EER 8.84→5.30% — `trainable_last_n`보다 우월 [R4, R14].
- **레이어 융합 필수.** 현재 softmax 가중합은 최소 버전 → 어텐션 기반 융합(SLS/MoE)으로 업그레이드 여지 [R2~R5].
- **one-class 진화**: OC-Softmax → SAMO(화자별 다중중심) → QAMO(품질-aware). real 다양성이 크면 다중중심으로 [R8, R9].
- **음악이 speech 모델의 최대 약점**: Deepfake-Eval-2024에서 배경음악이 정확도 17.94%↓ [R11] → 음악 별도 경로 필수.
- **L4 예산**: frozen SSL 2~3 백본 앙상블은 60분 내 여유. Demucs 전량은 시간 초과 위험.

### 2.2 생성 지형 (축 A 실행) — `01_generation.md`
- **생성기 "계열" 다양성이 unseen 일반화의 1순위 레버.** 목표: **8계열 / 약 15개 생성기**.
- **재합성(코덱/보코더)이 최고 가성비 fake 소스** — 텍스트·프롬프트 없이 real을 통과시켜 **내용·화자·언어·길이가 100% 동일한 완벽 매칭 페어**를 대량 생성 → 편향 제거에 결정적. 라이선스도 대부분 MIT.
- **1차 구축 세트**: 코덱4(EnCodec/DAC/SNAC/Mimi) + 보코더3(HiFi-GAN/BigVGAN v2/Vocos) + TTS 4계열(CosyVoice2·F5-TTS·GPT-SoVITS·StyleTTS2) + VC 2(kNN-VC + RVC/Seed-VC) + 음악2(MusicGen/Stable Audio Open).
- **라이선스는 코드/가중치 분리해서 판단.** NC 가중치도 이 대회(비영리)엔 사용 가능(출처 명기). 제출물엔 탐지기 가중치만 들어가므로 so-vits-svc(AGPL) 등 카피레프트도 데이터 생성엔 무해.
- **진짜 리스크는 VRAM이 아니라 의존성 충돌** → 생성기별 독립 venv/docker 필수.
- **코덱 재합성 라벨 주의**: 동일 코덱 통과 real 소량을 포함해 "코덱=fake" 편향 방지.

### 2.3 데이터 구성 (축 A 설계) — `01_data.md`
- **공개 데이터셋으로 계열 커버리지 확보**: MLAAD(78 아키텍처)·**SpeechFake(40 도구, 한국어 포함)**·CodecFake·ASVspoof5.
- **음악 fake 공개셋**: SONICS(Suno/Udio 97k곡)·FakeMusicCaps(5 TTM)·CtrSVDD/SingFake — 대부분 CC-BY-NC → 자체 생성 병행 필요.
- **편향=shortcut이 실증됨**: 조작본 앞머리 무음만으로 98%+ 정확도 [2412.00175]. **매칭 페어 + 동일 후처리 분포**가 데이터 측 핵심 방어.
- **한국어 라이선스 층위**: AI-Hub(비상업·재배포 금지, 원본으로만), KsponSpeech/Zeroth(CC-BY), Common Voice(CC0). **한국어 fake는 대부분 자체 생성**.
- **제출물에 raw 미포함**(가중치만)이라 비상업 데이터 학습이 규정과 정합 — 단 보고서에 명시.
- **unseen 검증**: 생성기 leave-one-out + 코덱/언어 holdout + 외부벤치(ITW/Deepfake-Eval/SingFake, 학습 금지). 로컬 지표 > 리더보드.
- **2차 보고서**: Datasheets for Datasets 7축 + 편향 감사 통계표 + 라이선스 표 + 재현성. 포렌식(국과수) 맥락상 윤리·법적 서술 가중.

### 2.4 음악·성분 (축 C 확장) — `01_music_component.md`
- **"음악 위조"는 SVDD(노래 목소리)가 아니라 SSD(곡 전체가 AI 생성인가)** — SONICS/FakeMusicCaps 계열이 정답. speech SSL로는 실패.
- **AI 음악은 뉴럴 보코더 스펙트럴 지문(Suno 16kHz 하드컷오프, 1–8kHz 아티팩트)으로 in-domain 99%+ 탐지되나 unseen에 취약** → **아티팩트 헤드 + MERT(음악 내재특징) 헤드 이종 융합**으로 방어.
- **소스분리는 "음성 fake" 정확도엔 생각보다 안 중요** — 최신 연구상 **mix > 분리 보컬**, 반주는 데이터 증강처럼 작동 [2509.14675]. Demucs의 진짜 용도는 **presence 게이팅 + 앙상블 다양성**. 전량 분리는 예산상 금지, **music-present 게이팅 + htdemucs 단일**.
- **presence(10%)는 값싼 확정 이득**: Silero-VAD(voice) + PANNs/YAMNet(music), AUC라 임계값 불필요. **우선 착수**.
- **5-출력 구조**: 공유 SSL 멀티헤드(3 fake) + 경량 presence 2모델. fake 헤드에만 이종 백본(WavLM/MERT/±XLS-R) 융합 집중.
- **혼합 샘플 합성**: real/fake 음성 × real/fake 음악을 믹싱해 4-케이스 라벨 생성.

### 2.5 운영·인프라 (운영) — `01_ops.md`
- **한계이득 순위**: MUSIC_FAKE(27%, 헤드룸 최대)가 1위 투자처. FILE(45%)은 성분 파생이라 반쯤 무료지만 **좋은 집계기(learned/logistic)**가 없으면 흘린다. 존재(10%)는 조기 확보 후 banking.
- **EER은 랭킹 지표** → 캘리브레이션이 아니라 **분리도** 최적화(OC-Softmax + pairwise ranking). 캘리브레이션은 FILE 집계에만.
- **성분별 EER은 "성분 포함 샘플에서만"** → 학습은 label-masking, 추론은 항상 5값 출력(서버가 필터, 0으로 죽이지 말 것).
- **아키텍처 = 하이브리드(옵션 C)**: 공유 SSL 멀티헤드 + 음악 전용 브랜치 + 게이팅된 선택적 Demucs.
- **60분 추론에서 시간이 병목**(VRAM 아님). Demucs 전량이 지배 제약 → 게이팅 + fp16 + 앙상블 ≤3.
- **오프라인 제출 3대 실패**: 런타임 HF 다운로드(가중치 동봉 + `HF_HUB_OFFLINE=1`), 설치 10분 초과(버전 고정·wheelhouse), 경로 하드코딩. **baseline_submit.zip을 가장 먼저 해부**.
- **학습환경**: 본학습 A100(RunPod/Vast), **추론 리허설은 반드시 L4**(대회 서버와 동일 GPU로 60분/22GB/10분 실측). 로컬 MPS는 프로토타입.

---

## 3. 리서치가 확정한 핵심 기술 결정

1. **모델은 5-출력 하이브리드로 재설계** — 공유 SSL 멀티헤드(FILE/VOICE_FAKE + VOICE/MUSIC_PRESENT) + **음악 전용 브랜치(MERT + 보코더-아티팩트 헤드)**. 현재 단일 `fake_prob` 계약을 폐기하고 5-출력 dict로.
2. **손실은 분리도 중심** — 각 fake 헤드 OC-Softmax(+pairwise ranking), presence 헤드 BCE, 성분 fake는 label-masking.
3. **데이터는 매칭 페어 + 계열 다양성** — 재합성(코덱/보코더)으로 완벽 페어 대량 확보 + TTS/VC 4~6계열 + 음악 TTM. 모든 후처리(전화망 코덱·잡음)는 real/fake 대칭 적용.
4. **음악을 1순위로 투자** — 27% 실효 + 헤드룸 최대. MERT + SONICS/FakeMusicCaps + 자체 TTM(YuE/ACE-Step/Stable Audio Open).
5. **presence를 조기 확보** — Silero-VAD + PANNs로 저비용 10점.
6. **추론 예산은 게이팅으로 관리** — Demucs는 music-present 파일만, fp16, 앙상블 백본 2~3개.
7. **검증은 생성기 LOO + 성분-조건부 EER** — `compute_eer`를 5-출력·마스킹으로 확장, 로컬 unseen을 1순위.
8. **2차 보고서를 처음부터 병행** — 데이터 구성 결정·라이선스·편향 감사·ablation을 실시간 기록.

---

## 4. 현재 코드베이스 갭 (재설계 대상)

| 파일 | 현재 | 필요 |
|---|---|---|
| `src/model.py` | 단일 `DeepvoiceDetector`, `fake_prob` [0,1] | **5-출력 멀티헤드 + 음악 브랜치(MERT)** |
| `src/train.py:compute_eer` | 단일 P(fake) EER | **5-출력·성분조건부 마스킹 EER + 최종점수(0.9ADS+0.1CPS) 추정** |
| `src/infer.py:write_submission` | 단일 `{id, prob_fake}` | **5컬럼(sample_submission 실측 규격) + submit.zip 오프라인 패키징** |
| `src/dataset.py` | `path,label,generator` | **성분 라벨 컬럼**(`has_voice,has_music,voice_fake,music_fake`) |
| `src/separation.py` | Demucs 폴백 계약(양호) | **music-present 게이팅** 연동 |
| (신규) presence | 없음 | **Silero-VAD + PANNs** 경량 경로 |
| (신규) 음악 fake 데이터 | 없음 | **SONICS/FakeMusicCaps + 자체 TTM + real 음악** |
| `configs/base.yaml` | 단일태스크 하이퍼 | **멀티태스크·음악브랜치·LoRA·게이팅·fp16 키** |

상세 실행 계획: `docs/PLAN.md`
