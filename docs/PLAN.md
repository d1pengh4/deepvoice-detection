# 마스터 플랜 (PLAN) — 딥보이스 대회 실행 계획

> 작성 2026-08-29. 근거: `docs/RESEARCH.md`, `_workspace/01_research/*`, `_workspace/00_input/competition_facts.md`.
> 남은 기간: 리더보드 마감 **09-29** (약 4.5주), 2차 자료(코드+HWP 2종) **10-05**.
> 이 문서는 착수 전 "완벽한 계획" 초안이다. 사용자 확정 후 코드 착수.

---

## 1. 지도 원칙

1. **한계이득 순으로 투자한다** — 실효 가중치 × 헤드룸. 순서: **음악 위조(27%) → FILE 집계(45%, 파생) → presence(10%, 저비용) → 음성 위조(18%, 강점 유지)**.
2. **unseen이 진실이다** — 로컬 생성기 leave-one-out을 리더보드보다 1순위로 신뢰. 성분-조건부 EER로 검증.
3. **편향이 곧 붕괴다** — real/fake 매칭 페어 + 동일 후처리 분포. 증강은 라벨 대칭 적용.
4. **다양성이 일반화의 연료다** — 생성기 계열, 백본, 경로(mix/vocal)의 이종성을 최대화.
5. **2차 서면이 순위를 만든다** — 데이터 구성·편향 감사·ablation·라이선스를 처음부터 실시간 문서화.
6. **오프라인 예산 안에서 설계한다** — 추론 60분/L4 22GB/설치 10분을 상시 제약으로. 시간이 병목.

---

## 2. 목표 아키텍처 (5-출력 하이브리드, 옵션 C)

```
입력 wav (16kHz mono, 4s~60s; stereo→mono, mp3/flac 디코딩)
   │
   ├─[경량·병렬] Silero-VAD ──────────► VOICE_PRESENT_PROB   (AUC)
   ├─[경량·병렬] PANNs/YAMNet(+CLAP) ─► MUSIC_PRESENT_PROB   (AUC)
   │
   ├─[주 경로: mix 입력] 공유 SSL 백본(+레이어융합, AASIST-lite)
   │     · XLS-R-300M / WavLM-large (이종)      ─┬─ VOICE_FAKE_head (OC-Softmax)
   │                                             └─ FILE_FAKE_head  (집계/독립 헤드)
   │
   ├─[음악 전용 브랜치] MERT + 보코더-아티팩트 헤드(고주파/CQT) ─► MUSIC_FAKE_head
   │
   └─[선택·게이팅: MUSIC_PRESENT>τ 파일만] htdemucs 분리
         └─ vocal/accomp stem → VOICE/MUSIC_FAKE 보조점수(앙상블 다양성)

융합(성분별 독립, unseen holdout에서 가중치 학습):
   VOICE_FAKE = fuse(mix헤드, vocal-stem헤드)      · VOICE_PRESENT 게이트
   MUSIC_FAKE = fuse(MERT헤드, 보코더-아티팩트헤드) · MUSIC_PRESENT 게이트
   FILE_FAKE  = learned/logistic( voice_fake, music_fake, presence )   ← 45%, 집계 별도 투자
```

**계약(신규):** `forward(wav) -> {file_fake, voice_fake, music_fake, voice_present, music_present, loss, emb}`. 추론은 항상 5값 출력(게이팅으로 0 처리 금지 — 서버가 성분 필터). 학습은 성분 fake에 label-masking.

**손실:** fake 헤드 = OC-Softmax(+pairwise/soft-EER ranking), presence 헤드 = BCE, 성분 fake = 마스킹. EER은 랭킹 지표라 분리도 최적화가 목표.

---

## 3. 데이터 계획

### 3.1 생성기 세트 (8계열 / ~15 생성기, 매칭 페어 우선)
| Tier | 생성기 | 계열 | 매칭 |
|---|---|---|---|
| 0 | EnCodec, DAC, SNAC, Mimi | 뉴럴코덱 재합성 | **완벽**(real 통과) |
| 0 | HiFi-GAN, BigVGAN v2, Vocos | 보코더 재합성 | **완벽**(mel→wav) |
| 1 | CosyVoice2(ko), F5-TTS, GPT-SoVITS(ko), StyleTTS2 | TTS 4계열 | 내용/화자 매칭 |
| 2 | kNN-VC, RVC 또는 Seed-VC | VC 2계열 | 화자 매칭 |
| 3 | MusicGen, Stable Audio Open (+YuE/ACE-Step) | 음악 TTM | real 음악 페어 |

### 3.2 데이터 소스
- **Real 음성**: KsponSpeech·Zeroth·Common Voice-ko(재배포 유연, fake 생성 원본) + AI-Hub(원본으로만) + LibriSpeech/VCTK/MLS/Common Voice(다국어 일반화).
- **Real 음악**: FMA·MUSDB18·MTG-Jamendo(트랙별 라이선스 확인).
- **공개 fake 시드**: MLAAD·SpeechFake(한국어)·CodecFake·ASVspoof5(음성), SONICS·FakeMusicCaps·SingFake(음악).
- **외부 벤치(학습 금지)**: In-the-Wild·Deepfake-Eval-2024·SingFake — unseen 시험지.

### 3.3 편향 제어 (데이터 늘리기 전 감사)
매칭 페어 · 무음/VAD shortcut 제거 · 코덱/샘플레이트 대칭 · 라우드니스 정규화 · 길이/언어 분포 일치 · 화자 누수 차단 · 음악/혼합 3유형 균형 · 통계표 증명. 상세 체크리스트 `_workspace/01_research/01_data.md §3`.

### 3.4 전화망 도메인
16k→8k→코덱(G.711/AMR-NB/GSM-FR)→16k 왕복 + 밴드패스(300–3400Hz) + 회선잡음. **real/fake 동일 확률·파라미터**. 클린/광대역도 유지(평가셋이 8kHz만이라는 보장 없음).

### 3.5 manifest 스키마 확장
현행 + 성분 라벨: `path,label,source,generator,orig_id,lang,sr,dur,codec,split,notes` + **`has_voice,has_music,voice_fake,music_fake`**. 혼합 샘플 프로그램 합성으로 4-케이스 라벨 생성.

### 3.6 unseen 검증 프로토콜
생성기 LOO(핵심) + 코덱 holdout + 언어 holdout + 음악 TTM LOO + 외부벤치 상시 평가. 성분-조건부로 EER 계산(voice-present에서만 VOICE-EER 등).

---

## 4. 우선순위 로드맵 (한계이득 순, 단계적)

### Phase A — 골격 + 저비용 확보 (1주차)
1. **baseline_submit.zip 해부** → 제출 규격(파일명·컬럼·id) 실측. `infer.py` 5컬럼 재작성.
2. **5-출력 계약 확정** → `model.py`/`train.py`/`infer.py` 동시 반영(스모크 테스트).
3. **presence 경로**(Silero-VAD + PANNs) → CPS 10점 조기 확보(banking).
4. **frozen XLS-R 멀티헤드 베이스라인** + 생성기 LOO holdout 세팅 → 첫 unseen 성분별 EER 기준선 + 첫 제출.

### Phase B — 음악 축 (2주차, 최대 한계이득)
5. **음악 fake 데이터**: SONICS/FakeMusicCaps + real 음악 매칭 + 자체 TTM(ACE-Step/Stable Audio Open) + 코덱/보코더 재합성.
6. **음악 전용 브랜치**: MERT + 보코더-아티팩트 헤드 → MUSIC_FAKE(27%) 대폭 개선.
7. **혼합 샘플 합성** + 4-케이스 라벨 → 멀티헤드 공동학습.

### Phase C — 데이터 다양성 + 일반화 (2~3주차)
8. **생성기 세트 대량 생성**(Tier 0~2, 격리 환경 팬아웃) + 편향 감사 통계표.
9. **전화망 캐스케이드** real/fake 대칭 적용 + RawBoost on/off A/B(holdout 검증).
10. **LoRA + MLDG**(생성기 LOO 메타학습), 레이어-어텐션 융합 A/B.

### Phase D — 앙상블 + FILE 집계 + 캘리브레이션 (3~4주차)
11. **이종 백본 앙상블**(XLS-R/WavLM/MERT) + mix/vocal 경로 융합.
12. **FILE 집계기**(45%): learned/logistic 융합, unseen holdout에서 가중치 학습.
13. **L4 추론 리허설**: 60분/22GB/10분 실측, Demucs 게이팅 프로파일링, fp16.

### Phase E — 마감 + 2차 자료 (4~5주차)
14. 제출 예산(1일3회) 큰 가설만 소비, 로컬 unseen ↔ LB 상관 모니터링.
15. **2차 보고서 2종(HWP)** 완성: 학습데이터 구성 보고서 + 모델개발 보고서(ablation·라이선스·재현성).

---

## 5. 인프라 / 제출 (확정: Google Colab · 솔로)

**환경 = Google Colab.** 세션 제한·GPU 티어 변동·영속성 부재가 새 제약이다. 아래로 대응.

- **GPU 티어**: Colab은 T4 16GB(무료) / L4 22GB / A100 40GB(Pro·Pro+, compute unit 소모)로 변동. → **frozen SSL 전략이 Colab에서 더 유리**(백엔드+헤드만 학습, T4에서도 fp16으로 가능). LoRA/부분해동은 L4/A100 확보 시에만.
- **영속성**: `/content`는 세션 종료 시 소멸 → **Google Drive 마운트**에 데이터·manifest·체크포인트·`_workspace/` 저장. 학습은 **checkpoint/resume 필수**(세션 12~24h 끊김 대비, best.pt를 Drive에 자주 저장).
- **SSL 특징 사전계산(핵심 최적화)**: SSL이 frozen이므로 레이어별 hidden states를 **1회 추출해 Drive에 캐시** → 매 epoch 재계산 회피, Colab 세션 시간을 백엔드 학습에 집중. Colab 제약을 이득으로 전환.
- **데이터 생성(격리)**: 생성기별 의존성 충돌이 크므로 **생성기마다 별도 Colab 노트북/런타임**(팬아웃을 솔로+세션제한상 순차 진행), 산출물은 Drive `data/generated/<gen>/`로.
- **추론 리허설**: Colab에서 **L4 런타임 선택**(대회 서버와 동일 GPU) → 60분/설치10분/22GB를 실측. 이것이 오프라인 제출 검증의 핵심.
- **오프라인 패키징**: 가중치 zip 동봉, `HF_HUB_OFFLINE=1`/`TRANSFORMERS_OFFLINE=1`, 로컬경로 로드, requirements 버전 고정(+wheelhouse), 경로 하드코딩 금지. Colab에서 오프라인 환경 모사 후 제출.
- **예산**: 앙상블 백본 ≤3(Colab compute unit 절약), fp16 상시, Demucs music-present 게이팅, 윈도우 수 상한.
- **가중치 크기 추정**: XLS-R 1.2GB + WavLM 1.2GB + MERT 0.4GB + Demucs 0.3GB ≈ 3GB (10GB/32GB 한도 내).
- **솔로 운영**: Phase를 순차 진행(병렬 인력 없음). 하네스 에이전트로 리서치·설계·검증을 보완. compute unit이 희소자원이므로 로컬(MPS)에서 코드·데이터 파이프라인을 최대한 검증 후 Colab에서 학습만.

---

## 6. 2차 서면 (70점) 병행 계획

- **학습데이터 구성 보고서(HWP)**: Datasheets 7축 + 편향 감사 통계표 + unseen 설계 + 라이선스 표 + 재현성. 아웃라인 `_workspace/01_research/01_data.md §6`.
- **모델개발 보고서(HWP)**: 5-출력 설계 근거(가중치 분해) + ablation 표(unseen EER 변화) + 외부모델 라이선스 + L4 60분 프로파일 + 재현 원커맨드.
- **원칙**: 데이터/모델 결정을 내리는 즉시 근거·통계·라이선스를 `_workspace/`에 기록 → 마감 직전 몰아쓰기 방지.

---

## 7. 리스크 & 대응

| 리스크 | 수준 | 대응 |
|---|---|---|
| 음악 fake 데이터 부족 | 높음 | 공개셋 + 자체 TTM(Apache) + real 음악 재합성으로 계열 확보 |
| 5-출력 계약 변경 파급 | 높음 | model/train/infer 동시 수정, 스모크 테스트 게이트 |
| 추론 60분 초과 | 중 | Demucs 게이팅, 앙상블≤3, fp16, L4 실측 |
| 증강 역효과(RawBoost) | 중 | holdout on/off A/B 후 채택 |
| 편향 학습(채널/무음) | 중 | 매칭 페어·대칭 증강·무음 트림 |
| 오프라인 제출 실패 | 중 | baseline 해부, 로컬 오프라인 모사 검증 |
| 라이선스 감점 | 중 | 사용 자원 라이선스·출처 실시간 기록 |

---

## 8. 결정 사항

1. **컴퓨트 환경** — ✅ **확정: Google Colab** (§5 반영). frozen SSL + Drive 영속성 + SSL 특징 캐시 + L4 추론 리허설.
2. **참가 형태** — ✅ **확정: 솔로**. Phase 순차 진행, 하네스 에이전트로 보완.
3. **음악 축 착수 시점** — 기본값 **음악 우선(Phase B)** 채택(리서치 권고, 최대 한계이득). 단 Phase A에서 안전한 frozen 골격을 먼저 세운 뒤 진입하므로 리스크 관리됨. 이견 시 변경.
4. **문서 갱신 범위** — 기본값 **경량 정정**: `STRATEGY.md`/`DATA_PLAN.md` 상단에 5-출력 교정 배너 + `RESEARCH.md`/`PLAN.md` 포인터 추가(기존 서술 보존). 전면 개정 요청 시 진행.

**착수 전 사용자 제공 필요물:** 대회 `open.zip`(baseline_submit.zip + sample_submission.csv + dummy test) 다운로드 — 제출 규격 실측과 Phase A의 전제.

> 위 4개가 정해지면 Phase A(골격 + 저비용 확보)부터 착수한다.
