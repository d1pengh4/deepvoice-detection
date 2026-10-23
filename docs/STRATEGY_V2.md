# 전략 V2 — 3개 서브에이전트 종합 (2026-09-01)

> moonshot v1/v2 연속 실패 후, 앙상블·데이터·리서치 3개 에이전트를 병렬 투입해 도출한 근거 기반 재편 전략.
> 함께 볼 것: submissions/VERSIONS.md, docs/REPORT_MODEL.md, docs/REPORT_DATA.md.

## 0. 실측 좌표 (모든 판단의 기준)

가중EER = 0.5·FILE + 0.2·VOICE + 0.3·MUSIC. FILE ≈ max(vf, mf) (presence≈0.99).

| 제출 | 총점 | ADS | 결론 |
|------|------|-----|------|
| 베이스 | 0.6909 | 0.6578 | DF-Arena+PANNs+HTDemucs |
| **v3** | **0.7004** | **0.6683** | +SONICS 음악 (+0.010) ✅ **현재 최고·안전바닥** |
| moonshot v1 | 0.6823 | 0.6482 | +frozen 음성융합 (−0.020) ❌ |
| moonshot v2 | 0.6364 | 0.5972 | +파인튜닝 음성융합 (−0.071) ❌❌ |

## 1. 왜 3연속 실패했나 (3 에이전트 수렴 진단)

**근본 원인 = DF-Arena를 베이스로 고집한 것.**
- **리서치(arXiv 2509.02859)**: DF-Arena-1B는 **clean 최적화** 모델. 실환경(전화/잡음/압축)에서 "confidently wrong". 단일 모델은 실환경 pooled EER 14~20%대. 어떤 모델도 모든 데이터셋을 못 이김.
- **앙상블(수학)**: FILE=max(vf,mf)라 음성 오판이 VOICE(20%)+FILE(50%)=실효 70% 타격. 캘리브레이션은 EER 불변이라 못 고침. 융합 기교로 못 여는 구조.
- **데이터**: ASVspoof(영어) 학습 → 모델이 "영어=real" shortcut → 한국어 real을 fake로 오판. 강할수록(파인튜닝>frozen) 더 확신적 오판.

**핵심: "DF-Arena + 우리 모델" 구도는 구조적으로 막혀 있다. 우리 모델이 강할수록 앙상블을 더 끌어내린다.**

## 2. 새 방향 (근거 확립) — DF-Arena 교체

리서치가 찾은 top 방향(2024 선행대회 236253 공개 10위 솔루션 = AASIST+DANN+RawBoost+overlap+DeepFilterNet):

**★핵심 전환: DF-Arena as-is 융합 포기 → 실환경 일반화 모델로 교체/재학습.**

### 2.1 모델 교체 후보 (DF-Arena보다 일반화 우수, 배포 가능)
| 모델 | 성능 | 배포성 | 비고 |
|------|------|--------|------|
| **Nes2Net** (WavLM+nested) | ASVspoof+**노래딥페이크 SOTA** | **Apache-2.0, 사전학습 체크포인트** | ★최우선. 음악축까지 커버 |
| **XLSR+SLS** | ASVspoof21 DF **1.92% EER**, DF-Arena 리더보드 오픈소스 일반화 1위 | 코드공개 | backend가 다층 민감도 |
| XLSR-Mamba/TCM | 오픈소스 2~3위 | 코드공개 | |

→ "프론트엔드(XLS-R/WavLM)는 유지, **backend를 SLS/Nes2Net류로 + 실환경 증강 학습**"이 결론.

### 2.2 실환경 증강 (최대 레버, 우리 augment.py 확장)
- 코덱: Opus/AMR-WB/MP3/Speex/AAC 랜덤 (현재 AMR/GSM/G711 → 확장)
- 8kHz 대역제한 + **패킷로스**(랜덤 프레임 드롭, 신규) + RIR + 잡음 + RawBoost
- clean 학습이라 코덱증강 효과 큼 (ASVspoof5와 달리).

### 2.3 DANN 도메인적응 (236253 검증, 신규)
- clean 학습 ↔ 실환경 테스트 간극 봉합. 도메인 판별기 + gradient reversal.

### 2.4 검증 지표 교체 (★반복된 착시 제거)
- "홀드아웃 EER 0.0"은 3번 속임 → 폐기.
- **새 게이트: held-out 한국어 bonafide(전화망 포함)에서 FP율 < 2~3%.** 통과 전엔 음성 융합 금지.

## 3. 우선순위 실행안

**즉시 (검증된 안전):**
1. v3(0.7004)를 안전 바닥 확정. 음성 as-is 융합 영구 동결.
2. 음악 경로 캘리브레이션-후-융합 + real음악 FP 방어 (+0.003~0.008 예상, 유일한 즉시 양의 레버).

**핵심 (0.8 경로):**
3. **Nes2Net 사전학습 체크포인트 확보** → 실환경 증강 + 한국어 데이터로 파인튜닝. DF-Arena 대체.
4. 검증은 한국어 real FP 게이트로. 통과 시에만 제출.
5. one-sided 게이트 융합 (DFA-confident-real 절대 불변) — 융합할 거면 이 방식만.

**데이터 (병행):**
6. 한국어 매칭 페어 (Zeroth/CommonVoice-ko + XTTS-ko/EnCodec 재합성). real·fake 언어 균형.
7. overlap 증강 (멀티보이스) + 캘리브레이션 (CPS).

## 4. 정직한 확률

- 음악만: ~0.708 상한 (0.8 아님).
- **0.8 = DF-Arena 교체(Nes2Net/SLS) + 실환경 증강 + 한국어 + DANN 성공** 시. 확률 ~15% (여러 신규 요소, 각 불확실).
- v3(0.7004) 방어 100%.

## 4.5 Nes2Net 통합 판정 (model-engineer 조사 완료)

**결론: WavLM 경로로 오프라인 통합 가능. 난이도 중. DF-Arena-1B(4GB) → WavLM-Large(316M) 교체로 zip 순감소.**

- **경로**: `WavLM_Nes2Net_X` (s3prl WavLM 2파일 `WavLM.py`+`modules.py`가 fairseq 불필요 순수torch → vendoring). wav2vec2 변형은 fairseq 필수라 **금지**(ABI 붕괴).
- **체크포인트**: VOICE=Nes2Net-X **In-the-Wild val-aug(5.15%)** — clean 최적(1.49%) 좇지 말 것(3번 착시). MUSIC=CtrSVDD X_SeLU(2.02%, demucs **vocal** stem에, SONICS 보완).
- **백엔드 511k params** 순수 PyTorch. 프론트 frozen + 레이어 weighted-sum.
- **출력 계약 지뢰**: Nes2Net raw score(>0.8 real). FILE=max(vf,mf)는 vf=P(fake)∈[0,1] 필요 → `1−sigmoid(score)` or softmax, **label index 방향 반드시 검증**(반전 시 전파일 오판). 한국어 held-out에서 Platt 캘리브레이션.
- **빌드**: 로컬(인터넷)에서 gdown으로 체크포인트+WavLM-Large.pt 받아 `submit_build_v4/model/nes2net/` 번들.
- **★한국어 FP 게이트**: 한국어 bonafide(전화망) held-out FP<2~3% 통과 전 voice 융합 금지. 미통과 시 대안(자체 XLS-R+AASIST 파인튜닝, 의존성 청정)으로 전환.
- **편입**: (A) one-sided 게이트 융합(v3 바닥 방어) 먼저 → (B) 완전 교체.

**실행 단계**: ① Nes2Net-X ITW + WavLM 2파일 + WavLM-Large.pt 로컬 확보 → ② vendored 코드만으로 오프라인 스모크(로드+추론+label방향) → ③ 한국어 FP 게이트 → ④ 통과 시 one-sided 융합 제출.

## 4.6 Nes2Net 실검증 결과 (직접 실행, 2026-09-01)

**★핵심 관문 통과: WavLM이 s3prl/fairseq 없이 오프라인 동작 확인.**

- **WavLM 2파일 vendoring 검증됨**: s3prl `upstream/wavlm/WavLM.py`+`modules.py`는 순수 torch(fairseq/s3prl 내부의존 0). 상대임포트 `.modules`→`modules`만 고치면 `WavLM(WavLMConfig())` 인스턴스화 + `extract_features()` 동작 확인. `expert.py`(s3prl 래퍼)는 불필요 — 우회.
- **★체크포인트 HF에 있음**: `nielsr/nes2net-checkpoints` (2026-03 업로드, gdown 불필요!). 3개 .pt 각 1.26GB = **WavLM-large + Nes2Net 백엔드 전체 state** (WavLM 사전학습 별도 다운 불필요). 단 이건 **CtrSVDD(노래 딥페이크) 버전**. 음성(ASVspoof/ITW) 체크포인트는 Google Drive만(README 표) → gdown 필요.
- **모델 구조**: `SSLModel`(hub.wavlm_large() + WeightedSum 25층 집계) + `Nested_Res2Net_TDNN`(백엔드, 1024 입력). s3prl 교체 지점 = `SSLModel.__init__`의 `self.model = getattr(hub,"wavlm_large")()` 1줄 → vendored WavLM 로드로 교체.
- **로컬 보존**: `_workspace/nes2net/` (wavlm_vendor 2파일 + WavLM_Nes2Net_X.py + X_SeLU + demo).

**남은 통합 단계 (명확)**:
1. **음성 체크포인트 확보**: Nes2Net-X ITW(val-aug 5.15%)는 Google Drive → gdown으로 로컬 다운. (HF는 노래 버전만) — 음성축용.
2. **SSLModel 교체**: `hub.wavlm_large()` → vendored `WavLM(cfg)` + 체크포인트의 WavLM 부분 로드. WeightedSum 등 나머지 그대로.
3. **오프라인 스모크**: s3prl 미설치 상태에서 체크포인트 로드+더미 wav 추론. **label 방향(pred=model(x)[:,1], >0.8 real) → P(fake)=? 반전 주의.**
4. **한국어 FP 게이트**: 한국어 bonafide(전화망) FP<3%. 통과 시에만.
5. **제출 통합**: submit_build_v4/에 vendored WavLM+Nes2Net+체크포인트 번들. DF-Arena voice 경로 교체(A: one-sided 게이트 / B: 완전교체). torchvision 스텁 상속.

**한국어 학습 중단 이유**: VITS-ko(MMS)가 uroman 로마자변환기 필요(미설치)로 한국어 fake 생성 병목. Nes2Net이 더 유망하여 전환. (재개 시 `pip install uroman` 또는 다른 한국어 TTS).

## 5. 출처 (리서치)
- DF-Arena 리더보드 한계: arxiv 2509.02859
- 236253 10위: github.com/Orca0917/fake-audio-detection (AASIST+DANN+RawBoost+overlap)
- Nes2Net: github.com/Liu-Tianchi/Nes2Net (Apache-2.0), arxiv 2504.05657
- XLSR+SLS: github.com/QiShanZhang/SLSforASVspoof-2021-DF
- 실환경 강건: arxiv 2504.12423, USTC-KXDIGIT 2409.01695, RawBoost 2111.04433
