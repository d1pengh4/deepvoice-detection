# 제출 버전 관리 (Dacon 236749)

각 제출 후보의 접근·변경점·점수를 기록.

## ★ 두 트랙 (파일명으로 구분)
- **안정 트랙 = `submit_stable_vN.zip`** — 검증된 개선만. 리스크 0. 목표 ~0.72~0.74. (v3 계보: DF-Arena+SONICS, 오류차단 완비)
- **도전 트랙 = `submit_moonshot_vN.zip`** — 0.8 겨냥 실험(학습 앙상블/강한 2차검출기). 고위험·고수익. 하드 벤치마크로 사전검증 후에만 제출.
- `submit_v1~v3.zip`은 초기 계보(v3=0.7004가 현재 안정 최고). 앞으로는 위 두 이름으로 분리.

| 버전 | 파일 | 핵심 접근 | 변경점(vs 이전) | 총점 | ADS | CPS | 비고 |
|------|------|----------|----------------|------|-----|-----|------|
| 베이스 | ~/Downloads/open/baseline_submit.zip | DF-Arena+PANNs+HTDemucs (zero-shot) | - | **0.6909** | 0.6578 | 0.9893 | 대회 제공, 제출 완료(기준선) |
| ~~v1~~ | `submit_v1.zip` | 베이스 + SONICS 음악 블렌딩 | requirements에 timm/fvcore 추가 | ❌ **실행 에러** | | | torchaudio.so 로드 실패(line 20). 원인: timm pip설치가 torch 업그레이드 |
| ~~v2(1차)~~ | — | 베이스 + SONICS, timm 동봉 | requirements=matplotlib만 | ❌ **실행 에러** | | | `ModuleNotFoundError: torchvision`(line 497). timm.layers가 torchvision 하드 의존, Dacon엔 torchvision 없음. torchaudio는 해결됨(진전) |
| **v2(최종)** | `submit_v2.zip` | 베이스 + **SONICS 음악 블렌딩** | timm 동봉 + **torchvision 스텁 동봉**(vendor/) | ⏳ 제출대기 | | | Colab Linux에서 torchvision 제거 후 재검증 완료. 예상 ~0.70(범위 0.67~0.73) |
| **v3 = stable** | `submit_stable_v3_BEST_0.7004.zip` | 베이스 + **음악 축 강건 앙상블** | MUSIC_FAKE = 0.25·DFA(stem) + 0.45·SONICS(풀믹스) + 0.30·SONICS(stem) | ✅ **0.7004** | **0.6683** | 0.9893 | **현재 안정 최고**. 오류 없이 채점 성공. 21분48초 |
| ~~moonshot v1~~ | `submit_moonshot_v1.zip` | v3 + 강건증강 음성모델(frozen) 앙상블 | VOICE_FAKE = 0.5·DF-Arena + 0.5·frozen강건모델 | ❌ **0.6823 (악화)** | 0.6482 | 0.9893 | **v3보다 −0.018**. frozen SSL+pooling이 실제 테스트 전이 실패. 교훈: frozen 안 됨 → 풀 파인튜닝 필요 |
| ~~moonshot v2~~ | `submit_moonshot_v2.zip` | v3 + ASVspoof 풀 파인튜닝 음성모델 | VOICE_FAKE = 0.5·DF-Arena + 0.5·파인튜닝(ASVspoof 25k) | ❌ **0.6364 (대폭 악화)** | 0.5972 | 0.9893 | **v3보다 −0.071**(frozen보다 더 나쁨). ASVspoof(영어) 파인튜닝이 한국어 real을 fake로 확신오판 → 융합 오염. **결론: 우리 음성모델은 강할수록 더 해로움. 음성축 완전히 닫힘** |

| **★agg_v4** | `submit_agg_v4.zip` | v3 + **집계 max→top-k평균** (무학습) | predict_fake 세그먼트 집계만 변경 | ✅ **0.7035** | **0.6717** | 0.9893 | **v3 대비 +0.0031!** 무학습·모델무변경. max집계 FP 가설 리더보드 확증. **현재 최고**. 22분 |
| ~~LOFO fusion~~ | `thebest.zip` | agg_v4 + XLS-R/AASIST LOFO | Kokoro-selected fusion을 untouched Speechify·GSM·G.711에 고정 검증 | ❌ **0.6457682116** | **0.6075952381** | 0.9893249735 | 외부 검증은 리더보드 전이를 예측하지 못함. agg_v4 대비 총점 -0.0577, 영구 폐기. |
| ~~v5 fullmix-file~~ | `submission_v5_fullmix_file.zip` | agg_v4 + direct full-mix DFA FILE evidence | 음성·음악 동시 존재 시만 full-mix 점수를 최대 20% 결합 | ❌ **0.7027324974** | **0.6708888889** | 0.9893249735 | **agg_v4 대비 −0.0008 미세 악화**. FILE 축 손대기 4번째 실패. 폐기. (제출 2026-09-03 19:40) |

## ★★ 확정된 교훈 (3연속 실측)
- 음악 SONICS: **+0.010** ✅ (유일하게 성공한 개선)
- frozen 음성 융합: −0.020 ❌ / 파인튜닝 음성 융합: **−0.071** ❌❌
- **→ DF-Arena 음성이 실제 테스트에서 우리가 만들 수 있는 어떤 모델보다 낫다. 음성 융합은 항상 해롭다(강할수록 더). 음성축은 우리에게 닫힘.**
- 개선 가능 영역: 음악(SONICS, 30%축)만. 나머지(FILE/VOICE 70%)는 DF-Arena가 천장.

## 원칙
- 루트의 `submit_vN.zip` = 업로드용. 작업 폴더는 `submit_build_vN/`.
- 한 번에 한 가지만 바꿔서 무엇이 점수를 올렸는지 귀속 가능하게.
- 검증 제약: 제출로만 확인(1일 3회). GPU 리셋 시 로컬 하드 검증셋으로 사전 측정.

## 상세
- **v1 (실패)**: `submit_build_v1/`. SONICS 음악 블렌딩 자체는 옳았으나 `requirements.txt`에 `timm==1.0.28`/`fvcore`를 넣은 게 치명적. pip이 timm 의존성으로 torch/torchvision을 업그레이드 → 사전설치 torchaudio의 `libtorchaudio.so`가 torch와 버전 불일치로 로드 실패(에러: line 20 `import torchaudio`). 베이스라인 requirements는 `matplotlib==3.9.2` **한 줄뿐**이었음.
- **v2 (수정본)**: `submit_build_v2/`. v1과 **추론 로직 100% 동일**(SONICS 0.5 블렌딩), 단 하나의 차이 = timm을 **pip 대신 소스로 동봉**. 
  - `vendor/timm/` (9.3MB, 순수 파이썬, compiled ext 0). `load_sonics_model()`에서 `sys.path.insert(0, vendor)` 후 sonics import.
  - `requirements.txt` = `matplotlib==3.9.2` (베이스라인과 바이트 동일) → **torch 런타임 무손상**.
  - 오프라인 실측 검증: torchvision·fvcore·safetensors·huggingface_hub **전부 차단**한 상태에서 동봉 timm만으로 SONICS 로드+forward 성공(모델은 pytorch_model.bin, safetensors 불필요). 즉 SONICS 추론의 유일한 비-베이스라인 의존성은 timm 하나이며 그것을 vendoring으로 해결.
  - zip 무결성 OK(383 files, store 모드). script.py py_compile OK.
  - **v2 1차 제출 실패**: `ModuleNotFoundError: torchvision`. timm.layers가 torchvision 하드 의존, Dacon엔 없음. → torchvision 스텁 추가로 최종 수정(아래 v3와 동일 인프라).
- **v3 (최종·업로드 대기)**: `submit_build_v3/` → 루트 `submit_v3.zip`. **음악 축만** 강화, FILE/VOICE/presence·집계는 baseline 바이트 동일(검증 없이 70% 축을 도박하지 않음).
  - `MUSIC_FAKE = 0.25·DF-Arena(반주) + 0.45·SONICS(풀믹스) + 0.30·SONICS(반주)`. 셋 다 [0,1] 확률 → FILE의 max()와 스케일 일관. SONICS 0.75 lean(전용 SOTA)+DFA 0.25 floor(OOD 보험), 두 SONICS 프레이밍(풀믹스=학습분포, 반주=음악성분 타깃)으로 프레이밍 불확실성 헤지.
  - 인프라: `vendor/timm/`(동봉) + **`vendor/torchvision/`(자가충족 스텁)**. requirements=matplotlib만.
  - **검증(건전·크로스플랫폼)**: 가짜 demucs로 실제 script.py import → **실제 `load_sonics_model`·`predict_sonics` 함수 호출**. 로컬(3.12) + **Colab Linux(py3.13, torchvision 실제 uninstall)** 양쪽에서 통과(스텁 사용 버전단언, music_fake∈[0,1], sine 0.80/noise 0.23/silence 0.075). zip 무결성 OK, root에 script.py/requirements.txt.
  - **예상 ~0.71**(범위 0.68~0.74). 음악(30%)만 개선하므로 이게 안전한 상한. 더 큰 상승(FILE/VOICE 70%)은 GPU 학습 앙상블 필요.

## L-series (MERT stem head, 2026-09)
| 버전 | 총점 | ADS | CPS | SHA256 | 변경 |
|---|---|---|---|---|---|
| submit_L4.zip | 0.7553182116 | 0.7293174603 | 0.9893249735 | (기록 생략) | 데이터 확대 헤드 (160/fam, real 600) |
| **submit_L5.zip** | **0.7575039259** | **0.7317460317** | **0.9893249735** | `08b804f2e81c54a9fe1a3a6fb0210e7a231a4da62877723487bb14f1fe7b7708` | L4 데이터 3-seed 앙상블 확률평균. **현재 floor** |
- 제출선택 = L5. L6(250/fam+voice500, degrade 0.6) 학습 진행 중 — 완주 시 seed0-2 헤드를 `_workspace/l6_full`에 스왑해 빌드.
