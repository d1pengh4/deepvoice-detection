# PROGRESS / HANDOFF — 다음 세션 인수인계

> **2026-09-14 채점: `submit_L7.zip` = 0.7530039259** (ADS 0.7267), **`submit_L8.zip` = 0.7522324974** (ADS 0.7259, 24분39초). 둘 다 floor L5(0.7575) 하회 → **L6계보 레시피(250/fam·voice500)가 L5 레시피(160/fam·voice200)보다 일관되게 ~0.004-0.005 낮음 확정**. L8(데이터2배+5seed)이 L7보다도 낮아 "데이터 확대" 축은 이 레시피에서 소진. **L9 = L5 레시피 재현(160/fam·600real·voice200·degrade0.6) + 5seed + L4-era 헤드 앙상블** — 캐시 리매핑으로 demucs 재계산 없이 진행(`scripts/build_l9_cache.py`, `_workspace/stems_l9.npz` 1540클립 선택). L8 SHA `5caec11176898b564ed51e6586243c1eeb58eb04dfba88b0e8a9633318ce1c7a`. **제출선택=L5 유지.**
>
> **★★★2026-09-13 신기록: `submit_L5.zip` = 0.7575039259** (ADS 0.7317, CPS 0.9893, 24분18초). L4(0.7553) 대비 **+0.0022 = 3-seed 앙상블 실효 확정**(L4 데이터로 학습한 seed 헤드 3개 확률평균). **제출선택=L5(새 floor).** 궤적: v4 0.7454→L1 0.7476→L2 0.7510→L3 0.7457→L4 0.7553→**L5 0.7575**. 살아있는 레버 3개: 데이터 확대(L4), 열화 매칭(L2), seed 앙상블(L5). 0.8은 ADS +0.048.
>
> **이전 신기록: `submit_L4.zip` = 0.7553182116** (ADS 0.7293, CPS 0.9893, 24분13초). L2(0.7510) 대비 **+0.0043 = 데이터 확대 축 실효 확인**(N_PER_FAM ~80→160, N_REAL 400→600).
>

> **2026-09-13 후반: `submit_L6.zip` 빌드·제공** = L6-partial(캐시된 클립 ~76%, 3,098 stems, 레시피 동일: 250/fam·600real·500voice·degrade0.6·3seed). inner-val EER 0.1514(0.1412/0.1527/0.1552). SHA `6141ed8b6fa5dbbc3216e813bba11b819f9fe3cd78f81655b7bfa2efaec2c504`. 스테이징 `_workspace/l6_full/`, 헤드 `_workspace/l6a_head/`. **제출선택=L5(0.7575) 유지** — L6은 진단 슬롯.
> - 경로 이슈 기록: 로컬 MERT on MPS·demucs on MPS 모두 병리적 행 → `DEV`/`DEMUCS_DEV` env 추가. protobuf 7.x → 3.20.3(GetPrototype). `SKIP_MISSING`/`FILL_ONLY`/`FEAT_CKPT` env 추가(캐시 부분학습·stem채우기·특징체크포인트). macOS jetsam(8GB 스왑)으로 프로세스 반복 사망 → 단일 프로세스 + 메모리 절감으로 안정화. 최종 완주는 Colab T4 `dv_mert`(stems_all.npz 업로드 + SKIP_MISSING → GPU MERT ~6분).
> - 풀데이터 L6 = l6_fill 재개(미계산 ~450클립 demucs) + 동일 파이프라인 재실행 필요 시 L9 후보.
>
> **2026-09-13 업그레이드 큐 가동:**
> - **`submit_L5.zip` 빌드 완료·검증됨** = L4 데이터 3-seed 앙상블(확률평균, seed 헤드 3개 추가 + script 앙상블 패치). SHA `08b804f2e81c54a9fe1a3a6fb0210e7a231a4da62877723487bb14f1fe7b7708`. 사전등록: L4 대비 ADS 비교로 seed-앙상블 효과 판정(기준선 L2=0.7510). 빌드 스테이징 `_workspace/l5_build/`.
> - **L6→L7→L8: Colab 3연속 eviction(~2h 수명, TooManyAssignmentsError 반복)으로 로컬 Mac 실행으로 전환:**
>   - L6 = 데이터 max-out(N_PER_FAM=250, N_REAL=600, N_VOICE=500) + DEGRADE_FRAC=0.6 + N_SEEDS=3
>   - L7 = L6과 동일 + DEGRADE_FRAC=0.9 (열화 비율 상향, L2 곡선 연장 탐색)
>   - L8 = L6과 동일 + REVERB_P=0.25 (level2+잔향만 = L3 과열화의 중간 탐색; `scripts/colab_train_head_voicerobust.py`에 REVERB_P env 추가됨)
> - **로컬 실행 수정사항(스크립트 패치됨):** demucs 4.1.0 인메모리 경로, `DEMUCS_DEV` env(demucs MPS가 GLU에서 병리적으로 느림 → cpu 강제), `STEM_CACHE` env(stems npz 캐시, demucs가 병목이라 재시작/후속 런 스킵), `CHUNK_K/CHUNK_I` env(클립 샤딩 → 다프로세스 워커로 demucs 병렬화 후 병합), voice 로딩 `Audio(decode=False)`+soundfile(datasets 5.x가 torchcodec 요구, 미설치 환경 대응).
> - **로컬 L6 상태:** `_workspace/l6_part{0,1,2}/` 3워커 demucs 샤딩 진행 중 → 완료 시 `stems_p{0,1,2}.npz` 병합 → 본런 캐시히트 → MERT+학습(수십분). L7/L8은 동일 클립셋(rng 고정)이라 캐시 재사용.
> - **생성 산출물 회수분(CPU 세션 완료 후 회수):** real_music +600(총 1202), encodec_music +100(총 270), dac_music 250(신규 계열, manifest_music_v2.csv 병합済, FAKE_GENS에 dac_music·riffusion 포함). **riffusion 300 + aldm1/aldm2/mg 증산분은 세션 eviction으로 소실**(미회수).
> - 헤드 회수 후 각각 v4-script에 스왑해 submit_L6+.zip 제작. 각 후보=슬롯 1개. **제출선택=L4(0.7553) 유지.**
>
> **2026-09-12 열화곡선 확정 + GPU 계정전환:** L3(L2+잔향/MP3/클리핑/넓은SNR)=0.7457, L2(0.7510) 대비 −0.0053 = **과열화 역효과. L2(전화코덱+잡음 SNR5~20)가 열화증강 피크.** 곡선: v4 0.7454→L1 0.7476→**L2 0.7510(peak)**→L3 0.7457. **제출선택=L2 유지.** L3 SHA 7bc47547.
> **★GPU 문제 해결:** eurochoic 계정 컴퓨트유닛 소진이 원인(CPU는 되나 GPU만 거부)→ **scriptpenguinc@gmail.com으로 CLI 재로그인**(token.json 교체, 기존 백업 token.json.eurochoic.*.bak). 새 계정 T4 정상. 다음: L2수위 고정 + 데이터확대(계열당100→150~200) 또는 seed앙상블. 0.8은 여전히 ADS+0.055.
>
> **★★★2026-09-12 신기록: `submit_L2.zip` = 0.7510110688** (ADS 0.7245, CPS 0.9893). L1(0.7476) 대비 +0.0034. **L2 = L1(voice-robust) + 대회 실환경 열화증강(전화코덱+잡음)을 학습 stem에.** SHA `ab6626792cb033fca87dccb8b35b3aa56ade5cd957418e39356c63912542a035`. **제출선택=L2(새 floor).** 검증: agg_v4 0.7035→v4 0.7454→L1 0.7476→L2 0.7510, **"학습 stem을 대회 열화 test에 매칭하면 오른다" 2연속 확증**(대회 오디오가 실제 열화됨 방증). 헤드 `_workspace/l2_head/music_head_l2_fp16.pt`. 다음 L3=열화 다양성 확대(RIR/MP3/코덱). 0.8은 여전히 ADS+0.055(레버만으론 멀음). best7(Suno/Udio)=0.7229 실패(보컬송 입력불일치).
>
> **★★2026-09-11 신기록: `submit_L1_voicerobust.zip` = 0.7476039259** (ADS 0.7207, CPS 0.9893). v4(0.7454) 대비 **+0.0022 = 음악 개선 첫 성공(0/4→1/5).** voice-robust 음악헤드(demucs 분리 stem으로 재학습=train/test 입력 불일치 해소)가 먹혔다. **제출선택=L1(새 floor). SHA 626377ba…**
> - **enh_voice(음성강화 denoise) = 0.7404, v4 대비 −0.0050 실패** — crude DSP denoise가 스푸핑 아티팩트까지 제거. 0.8/음성 경로는 crude denoise로 불가, 폐기.
> - **다음:** best-model(7계열=5+suno/udio, 같은 voice-robust) 완주 시 L1 초과 가능 → dv-d3 재시도 중(T4 eviction 복불복). 데이터 `/tmp/b7sub.tgz`(740클립) + `scripts/colab_train_head_voicerobust.py` + `scratchpad/best_d3.sh`. 0.8은 여전히 ADS +0.057 필요(음악 천장 ~0.77) → 보고서가 실질 레버.
>
> **★2026-09-10 종료 / 내일 재개 지점:**
> **내일 제출 슬롯 3개로 할 일:**
> 1. **`submit_L1_voicerobust.zip` 제출** (SHA `626377baad977a5a303597aab30b849659a363bbd05e3e2607547eaf37eb8aa4`). v4 단일변수=MERT 헤드만 voice-robust(demucs stem 학습). 사전등록 가설: ADS>0.7183이면 음악축 생존, ≤면 음악헤드 소진(0/5)→보고서.
> 2. **best-model(7계열) 학습 완주 후 제출** — GPU가 오늘 밤 내내 막혀(T4 Service Unavailable) 미완. 데이터·스크립트 준비됨: `/tmp/data_music7.tgz`(=data/generated 7계열: 기존5+**suno 220+udio 220**) + `scripts/colab_train_head_voicerobust.py`(FAKE_GENS에 suno/udio 포함). 실행: `scratchpad/best_run2.sh`(세션 재시도 내장) 재가동 → 헤드 `_workspace/best_head/` 회수 → v4에 헤드 교체해 제출빌드. L1 head는 `_workspace/vr_head/music_head_vr_fp16.pt`.
> **★0.8 전략 확정(중요):** 음악축은 천장 ~0.77(진단 실측, 음악 총기여 0.078 이미 대부분 확보). **0.8(ADS +0.061)은 음악으론 불가, 오직 음성/FILE 축(실효 70%)에서만 가능.** 진단 D2/D3가 FILE=음성주도임을 확정. 음성은 0/4(별도모델 융합→real FP 폭증)지만, **미시도 레버=DF-Arena 앞 음성강화(denoise/enhancement) 프론트엔드**(새 분류기 없이 열화 test음성을 clean화 → FP폭증 우회). 이게 0.8의 유일한 구조적 경로. `docs/METHOD_PLAN.md §7` 참조.
> - 인프라: Colab T4 저녁 내내 Service Unavailable. GPU무관 작업(제출빌드·진단·보고서) 우선.
>
> **★★방법론 필독: `docs/METHOD_PLAN.md`** — 현재 확정 방법(진단우선·3기둥·의사결정 규칙). 이 인수인계보다 먼저 읽고 그 방법을 따른다.
>
> **★2026-09-10 진단(축분해) + L1 후보 빌드:** 진단 3제출로 확정 — 음악 총기여 0.078(ADS), **음악이 유일 헤드룸 축**(음성/FILE-음성=DF-Arena near-ceiling). 상세 `docs/METHOD_PLAN.md §5.5`. → 타겟 L1 실행: **voice-robust 음악헤드 재학습**(demucs 분리 stem으로 train/test 입력 불일치 해소, `scripts/colab_train_head_voicerobust.py`, source-disjoint inner-val EER 0.108=LB예측 근거 아님). **제출물 `submit_L1_voicerobust.zip` SHA `626377baad977a5a303597aab30b849659a363bbd05e3e2607547eaf37eb8aa4`** = v4 단일변수(MERT 헤드 weights만 교체, 순수stem 0.65·script 전부 v4동일). **사전등록 가설: ADS > v4 0.7183이면 입력불일치가 병목이었음(음악축 생존), ≤면 음악헤드 개선 소진(0/5)→보고서 전면전환.** 오늘 슬롯 3/3(진단) 소진 → **L1은 다음 슬롯 제출**. v4=0.7454 floor 유지.
>
> **★2026-09-09 음악축 융합 튜닝 종결:** v7a/v7b(dual-view MERT mean stem+full) = 0.7168/0.7176 → v4 대비 **−0.028 회귀**. v5w·v6full·v7 **4연속 실패** → **v4=0.7454가 단단한 국소최적**(순수 stem MERT 0.65). full-mix 혼입은 음성오염 약점을 살려 회귀. 음성-혼합 하네스(`_workspace/voice_harness/`)도 미세순위 예측 실패(합성분포≠대회분포, offline이 이 영역선 LB 예측 불가). **결론: 제출=v4 유지(리더보드 제출선택에서 v4), 음악축 슬롯 소진. 다음=2차 보고서(70점).** 상세 메모리 [[dacon-236749-music-diagnostic]].
>
> **2026-09-08 20:14:54 제출 85332 확정:** `submit_trackB_mert_v6full.zip` 총점 **0.7114110688**, ADS **0.680531746**, CPS **0.9893249735**, 24분 19초. v4 대비 총점 **-0.0340071428**. v6full 채택 취소, 최고는 v4 **0.7454182116**. 아래 v6 제출 대기 기록보다 이 결과가 우선한다.
>
> 추가 코드 감사: paired LOFO의 12/12 개선은 `full_tensor`로 학습/epoch 선택한 동일 헤드를 full/stem 양쪽에 평가한 결과다. 독립적인 stem 학습 대조군 또는 배포 v4 전체 모델의 개선 증거가 아니다. 반복 seed도 같은 학습 코드를 재사용했다. MUSIC/FILE 개별 EER이 공개되지 않아 이번 ADS 하락을 특정 성분의 오탐으로 확정할 수 없다. 다음 순서: 별도 원곡/화자 기반 혼합 검증셋에서 실제 v4/v6 전체 추론 비교 → 데이터 확대 → frozen MERT temporal head 비교. GPU 재학습은 아직 시작하지 않았다.

> **2026-09-08 감사 정정(아래 이전 기록보다 우선):** real 600개는 200개 원곡에서 추출됐으며 현재 LOFO 분할에 119개 원곡의 train/val 교집합이 확인됨. 기존 0.1271/0.1883은 source-disjoint 검증 성적으로 사용 금지. 진행 중 paired T4는 로그 회수 후 종료. v4 실제 최고 0.7454182116은 유지. v5w는 여러 가중치가 함께 바뀌어 MERT peak 구간을 확정할 수 없음. 상세: `docs/MUSIC_VALIDATION_AUDIT_20260908.md`.

> ★★★2026-09-08 신규 최고 (음악축 돌파, 리더보드 실측): 검증된 MERT-v1-330M 음악 탐지기를 agg_v4의 MUSIC_FAKE에만 융합.
> - `submit_trackB_mert.zip` (MERT w=0.20) = **0.7146253545** (ADS 0.6841, CPS 0.9893, 추론 24분)
> - `submit_trackB_mert_v2.zip` (MERT w=0.30) = **0.7222110688** (ADS 0.6925)
> - `submit_trackB_mert_v3.zip` (MERT w=0.45) = **0.7339753545** (ADS 0.7056031746, CPS 0.9893249735)
> - `submit_trackB_mert_v4.zip` (MERT w=0.65) = **0.7454182116** (ADS 0.7183174603, CPS 0.9893249735, 추론 25분 11초) ← **현재 최고**
> - `submit_trackB_mert_v5w.zip` (MERT w=0.85 / SONICS full-mix w=0.15) = **0.7421396402** (ADS 0.7146746032, CPS 0.9893249735, 추론 24분 11초) — v4 대비 -0.0032785714. 단, MERT뿐 아니라 DFA/SONICS 가중치도 함께 바뀌었으므로 MERT 단일 가중치의 정점을 뜻하지 않는다.
> - 누수 수정 paired LOFO에서 MERT full-mix가 stem보다 3개 seed × 4 holdout = 12/12 비교에서 우수했다. 다음 제출 후보는 v4의 모든 가중치를 유지하고 MERT 입력만 stem→full-mix로 바꾼 `submit_trackB_mert_v6full.zip`.
> 음악 융합식 변경은 MUSIC_FAKE와 이를 사용하는 FILE_FAKE 출력에 모두 영향을 준다. FILE 결합 코드가 같다는 것은 FILE 예측값이 같다는 뜻이 아니다. MERT 실패 시 폴백은 있으나 agg_v4 점수나 60분 이내 완료를 보장하지 않는다.
> 근거 정정: 과거 0.1271/0.1883 LOFO는 real-source 교집합 때문에 절대 성능 근거로 사용하지 않는다. 다만 리더보드에서 v1→v4의 연속 상승은 MERT 신호의 전이 자체를 실증했다. v5w 하락은 여러 가중치의 동시 변경 결과라 MERT peak 추정에 사용하지 않는다.
> 2026-09-08 EnCodec 포함 5계열 실험도 동일한 누수 영향을 받으므로 인과적 해석은 폐기한다. 현 단계에서 EnCodec은 제출 헤드에 추가하지 않는다. 결과 보존: `_workspace/music_lofo_v5/`.
> 데이터 `data/generated/{musicgen,audioldm2,audioldm1,stableaudio,encodec_music,real_music}/`, 현재 채택 헤드 `_workspace/music_final/`(EnCodec 미포함). 누수 수정 결과는 `_workspace/music_clean_results/`, 상세 판정은 `docs/MUSIC_V6FULL_VALIDATION.md`. 다음: v6full 리더보드 실측 후 분기.
>
> 2026-09-03 리더보드 확정: `thebest.zip` = **0.6457682116** (ADS 0.6075952381, CPS 0.9893249735). LOFO 음성 융합은 실제 테스트에서 크게 악화해 영구 폐기한다. 직전 최고는 `agg_v4` = **0.7035039259** (ADS 0.6717460317, CPS 0.9893249735).
>
> 정리: 이전 대용량 ZIP/빌드/중복 체크포인트는 삭제했고 raw 검증 점수·코드·문서는 보존했다. `thebest.zip`은 성공본이 아니라 `agg_v4` 복원용 자산으로만 사용한다.

## ★ 세션 인수인계 (2026-09-03 20:30) — top-10 리서치 + 3트랙 중단

> v5 제출 실측: `submission_v5_fullmix_file.zip` = **0.7027** (ADS 0.6709). agg_v4 대비 −0.0008. **음성/FILE 축 손대기 4연속 실패 확증.** 리서치 결론은 `_workspace/TOP10_RESEARCH_VERDICT.md`.

top-10(~0.77, ADS +0.09 필요) 겨냥 3트랙을 병렬 착수 후 사용자 요청으로 **중단**. 각 트랙 냉정 판정:

- **레버1 음악 (CLAM/MusicDET) — ❌ 부정적.** CLAM(MERT+W2V2)을 로컬 CPU zero-shot 프로브한 결과 **무음·톤·노이즈·AM음악·test클립 전부 P(fake)=1.0으로 saturate.** 우리 4초-클립 도메인으로 zero-shot 전이 실패. logit 순서 잔존 여부는 미확인(중단). 채택 불가. `_workspace/leverA_music/` 미생성(결과는 이 노트에만).
- **레버2 Nes2Net 음성 스왑 — ⏸ 미결(체크포인트·코드만 확보).** HF 체크포인트 `_workspace/leverB_nes2net/ckpt/WavLM_Nes2Net_X_e54_seed42_valid0.03344.pt`(1.26GB) + `nes2net_infer.py`(11.7KB) 저장. **주의**: s3prl `normalize=True` per-utterance layer-norm을 프론트엔드에 맞춰야 함(작업 중단됨). **★한국어 real FP 게이트 미실행 — 채택 판정 전.** valid EER 0.033은 ASVspoof 자체셋 수치일 뿐 Dacon 전이 보장 아님.
- **보고서 트랙 — 🟡 부분.** `docs/REPORT_DATA.md` 갱신(105줄, 20:30). `docs/REPORT_MODEL.md`는 아직 초안(미착수). `_workspace/report_track/gaps.md` 미생성.

**다음 세션 재개점:** (1) Nes2Net에 s3prl layer-norm 적용 후 한국어 real FP 게이트(`_workspace/dfa_lofo_pair/`, `ffmpeg_confirm/` 재사용) — 게이트 통과 시에만 DF-Arena와 보수적 앙상블. (2) REPORT_MODEL 완성 + REPORT_DATA 검수. (3) 음악은 CLAM zero-shot 폐기 — MusicDET(normalizing-flow) 별도 검토 또는 SONICS 유지. **agg_v4=0.7035 fallback 절대 보존. 오프라인 지표로 채택 선언 금지(냉정).**

---

## ★ 최신 상태 (2026-09-03) — agg_v4 복원 및 새 개선 트랙

- `thebest.zip`에서 LOFO 호출·가중치를 제거해 리더보드 최고 `agg_v4`를 `build_agg_v4_recovered/`에 복원했다. 핵심 4개 모델 hash와 Python compile을 확인했다.
- 신규 후보 `submission_v5_fullmix_file.zip`: 분리 성분에서 계산한 기존 FILE 점수를 유지하고, voice+music 혼합도에 비례해 분리 전 full-mix DF-Arena 점수를 최대 20% 결합한다. VOICE/MUSIC/presence는 불변. ZIP CRC 통과, SHA-256 `533b0eac0b14d4a2397028f2f429ba59a83790e9a82d7578fead8972079516c3`.
- 현재 CPS가 0.9893249735일 때 총점 0.8에 필요한 ADS는 약 0.778964이며, 최고 ADS 0.671746와의 격차는 약 0.107218이다. v5 단일 변경으로 0.8을 보장하지 않는다.

### 2026-09-03 종료 시점 / 내일 재개 지점

### 2026-09-03 제출 후보 빌드

- 실 ffmpeg Speechify 100+100 검증: GSM EER DF-Arena **6.5%** / LOFO **13.0%** / fixed fusion **5.0%**; G.711 **1.0/13.0/1.0%**. 코덱에 융합식을 재조정하지 않았다. 결과는 `_workspace/ffmpeg_confirm/`.
- `submit_build_lofo_fusion/`: 기존 0.7035 agg_v4를 유지하고 VOICE에만 DF-Arena+LOFO 고정 logistic fusion을 추가. 604MB full checkpoint에서 가중치를 로드해 1.2GB base 가중치 중복을 제거했다.
- Colab L4 오프라인 load+CUDA forward 통과. 후보 ZIP `submission_lofo_fusion_candidate.zip`(5.3GB) CRC·필수 파일·압축본 Python 컴파일 검증 통과. SHA-256 `e9fc3c12122df6878ae76ed3b5f25220c69cf85ae96529e70f9856c73b66fb1e`. 리더보드 0.8은 실제 채점으로만 확정한다.

- Speechify 완전 홀드아웃 1-epoch 완료. 모델·raw score·결과를 로컬에 회수했다.
  - checkpoint: `_workspace/checkpoints_lofo_cal/speechify_epoch_0.pt` (604MB, SHA-256 `14d200baf9e00252196824fc541f095439074467442b964901889d802a2c8fce`)
  - raw: `_workspace/lofo_speechify/val_scores_epoch_0.npz`
  - Speechify LOFO EER clean/noise/phone = **4.21/10.39/5.20%**(쌍별 재평가 기준).
- 고정 임계값 전이는 부분 실패: Kokoro에서 정한 운용점을 Speechify에 적용하면 clean FP 10.9%, noise FP 8.3%·FN 13.3%. 단독 threshold 모델로는 채택 금지.
- DF-Arena와 동일 샘플 쌍별 평가 완료. raw arrays: `_workspace/dfa_lofo_pair/paired_scores.npz`.
  - DF-Arena Speechify EER clean/noise/phone = **0.50/19.60/35.15%**.
  - Kokoro로만 학습한 단일 logistic fusion을 untouched Speechify에 고정 적용: **0.24/6.66/6.19%**.
  - macro EER: DF-Arena **18.42%** → LOFO **6.60%** → fusion **4.36%**. 결과: `_workspace/dfa_lofo_pair/fusion_kokoro_to_speechify.json`.
  - 이는 지금까지 가장 강한 보완성 근거지만, 실제 코덱·대회 분포·리더보드 미확인이므로 0.8 달성을 선언하지 않는다.
- 실 ffmpeg GSM/G.711 평가용 새 L4 `dv-codec` 세션 생성. 604MB 모델을 40MB 16조각으로 전송 중이며 **10/16 완료** 시점에 마감. 로컬 전송 프로세스는 계속 실행 중일 수 있다.

#### 내일 첫 작업

1. `colab sessions`와 로컬 `colab upload ... part_*` 프로세스를 확인한다. 중단됐으면 원격에 없는 조각만 재전송한다.
2. 원격에서 `/content/part_aa*`를 순서대로 결합해 `/content/hardgate_v4_lofo/epoch_0.pt`를 만들고 SHA-256가 `14d200...c8fce`와 일치하는지 확인한다.
3. `_workspace/bundles/dv_codec_eval.tgz`를 풀고 `scripts/colab_eval_ffmpeg_confirm.py`를 백그라운드 실행한다.
4. Speechify real/fake 각 100개의 실 GSM/G.711 쌍별 score를 회수한다. Kokoro로 학습한 융합 계수 `[DFA=0.6011293749, LOFO=1.1615012169]`, intercept `-3.1992314677`를 재조정 없이 적용한다.
5. 코덱 gate 통과 시 0.7035 `agg_v4` 계보에 LOFO를 통합하고, L4 오프라인·추론시간·출력 CSV·ZIP 무결성을 검증한 뒤에만 제출 빌드로 확정한다.

- Kokoro source-disjoint calibration 2-epoch 실험 완료(`DONE_REJECTED`). epoch 0이 상대적으로 가장 안정적이었다.
  - extcal clean/noise/phone EER = **2.06/12.03/4.13%**(최종 epoch 1 참고).
  - epoch 0에서 extcal real로만 미리 정한 운용점(clean FPR 5%, noise/phone FPR 10%)을 Kokoro unseen에 적용하면 real FP = **4.1/4.7/2.6%**, fake FN = **0/2.9/1.5%**.
  - 단, 이 임계값은 조건별이며 두 번째 완전 홀드아웃 TTS에서 고정된 채로 재현되기 전까지 채택하지 않는다.
- Kokoro epoch 0 체크포인트를 `_workspace/checkpoints_lofo_cal/kokoro_epoch_0.pt`에 회수(604MB, SHA-256 `fdf5996d5b78c0169741cc12bd68940b5e2678d149f330a37c5bea0c21b591b4`).
- 두 번째 완전 홀드아웃은 **Speechify**. Colab `dv-cal`에서 1 epoch 실행 중이며 위 운용점을 Speechify 결과에 맞춰 재조정하지 않는다.
- 다음 gate: Speechify에서도 EER·FP·FN 유지 → Kokoro/Speechify 실 ffmpeg GSM/G.711 검증 → 기존 0.7035 모델과 오류 상관 측정 → 보수적 융합. 리더보드 0.8은 제출 실측으로만 확정한다.

- 외부 6종 TTS 균형셋(real 360, fake 360; 생성기당 60) clean 평가 완료.
  - hardgate epoch 2: EER **42.22%**, real FP@0.5 **58.33%**.
  - hardgate epoch 4: EER **43.47%**, real FP@0.5 **45.56%**.
- epoch 4 비균형 조건 평가도 clean/noise/DSP-phone/실 ffmpeg-phone EER가 각각 **39.0/38.5/41.5/29.5%**로 탈락했다.
- 따라서 v3의 한국어 VITS EER 0%는 생성기 불변 일반화 근거가 아니며, 두 체크포인트 모두 제출/앙상블 후보에서 제외한다.
- `scripts/colab_eval_external_unseen.py`는 전체 메타데이터에서 생성기별 균형 표본을 고르고 결과를 atomic write하도록 수정했다.
- `scripts/colab_finetune_v4_lofo.py` 추가: 외부 5개 생성기를 학습하고 Kokoro 전체를 완전 홀드아웃하며, 외부 real도 영상/source 그룹 기준으로 train/val을 분리한다.
- Colab L4 `dv-lofo` 세션에서 v4 작업 실행 중. 통과 기준은 unseen clean EER<10%, noise/phone<15%, unseen real FP<5%와 기존 한국어 gate의 동시 충족이다.
- 제출 빌드는 위 gate 통과 및 기존 최고 모델과 오류 상보성 확인 전까지 만들지 않는다.
- LOFO v4 Kokoro 홀드아웃 3-epoch 재현 완료(모델별 raw score 저장):
  - epoch 0 unseen clean/noise/phone EER = **1.51/4.28/3.02%**
  - epoch 1 = **1.77/3.28/1.51%**
  - epoch 2 = **0.26/3.28/0.26%**
  - 그러나 epoch 2 unseen real FP(clean/noise/phone)=**16.58/51.30/5.70%**로 raw 0.5 gate 탈락.
- epoch 0/1 체크포인트를 로컬 회수·해시 검증했으나, 이후 대화 밖의 동시 작업에서 `models_robust/`가 정리되어 현재 파일은 남아 있지 않다. raw score와 최종 JSON은 `_workspace/lofo_v4/`에 보존. 재현 가능한 seed/config는 유지된다.
- ASV+한국어 점수만으로 맞춘 Platt calibration은 외부 domain FP를 악화시켜 폐기. 다음 실행은 외부 real 및 5개 known TTS도 source-disjoint train/calibration/test로 분리한다.
- Kokoro 3-epoch 재현의 epoch 2 최종 EER(clean/noise/phone)=**0.26/3.28/0.26%**, raw real FP=**16.58/51.30/5.70%**. 전체 run은 `DONE_REJECTED`.
- 2026-09-02 후속: 새 L4 `dv-cal`에서 외부 real과 known TTS까지 source-disjoint train/calibration/test로 분리한 2-epoch 재학습 시작. 모든 epoch/checkpoint/raw score 보존 설정.

## 이전 상태 (2026-09-01 21시대) — 누수 없는 hard-gate 완료

- 현재 리더보드 최고: **`submit_agg_v4.zip` = 0.7035039259** (ADS 0.6717460317, CPS 0.9893249735).
- 기존 moonshot 음성 모델은 제출에서 모두 악화했으며, `colab_finetune_v2_korean.py`에는 한국어 샘플을 train에 넣은 뒤 일부를 val에도 넣는 **검증 누수**가 확인됐다. 과거 한국어/열화 EER 0.0은 채택 근거로 사용하지 않는다.
- 신규 `scripts/colab_finetune_v3_hardgate.py` 작성·컴파일 완료. 원본을 먼저 한국어 train/val로 완전 분리하고, 각 split에서 fake를 독립 생성하며, 합성 실패 무음은 제거한다.
- Colab L4 hard-gate 학습은 **완료(`DONE_ELIGIBLE`)**. 세션은 이후 회수됐고 체크포인트는 로컬에 보존했다.
- 성능 병목 2건 수정: (1) VITS 한국어 tokenizer가 매 문장마다 Uroman 규칙을 재컴파일하던 문제를 단일 Uroman 인스턴스 캐시로 해결, (2) 대규모 증강의 샘플별 ffmpeg subprocess를 내장 DSP 협대역+mu-law 경로로 전환. 최종 후보만 실제 ffmpeg 코덱 소수셋에서 재검증한다.
- ASVspoof 목표도 실제 bonafide 수를 넘겨 전체 스트림을 불필요하게 훑던 8,000에서 균형 5,000으로 교정했다. 새 실행에서 한국어 독립 합성 진행률이 정상 기록되는 것을 확인했다.
- 체크포인트는 한국어 real FP 및 clean/noise/phone EER 게이트를 모두 통과할 때만 `/content/hardgate/eligible.pt`로 저장한다. **통과 전 제출 통합 금지.**
- SLS 공식 구현도 확인했으나 fairseq에 강하게 결합되어 있어 대회 오프라인 환경의 ABI 리스크가 크다. 현재는 의존성 청정한 XLS-R(transformers)+AASIST hard-gate를 먼저 판정한다.
- **최종 결과**: epoch 4에서 누수 없는 한국어 clean/noise/phone EER=`0/0/0`, real FP=`0/0.5/0%`; epoch 2=`0/0/0`, real FP=`0/1/0%`. 단 train/val fake가 모두 VITS 계열이라 **동일 계열 일반화 결과일 뿐 0.8 근거로 확정 금지**.
- 로컬 모델: `models_robust/hardgate_ep4.pt`(현재 후보, SHA-256 `454b7a2d36daa2733d74ba1397f795370a98438699e0746177bf94c5fd4fe5a1`), `hardgate_ep2.pt`(비교, `704f474ebe9ed14dd01a198ad59fd038012a8c3736030ce0584e0c356d4048b2`).
- 외부 unseen 평가 스크립트 `scripts/colab_eval_external_unseen.py` 작성. 당시에는 아직 미측정이었으며, 실제 결과는 위 2026-09-02 항목으로 갱신했다.
- 사용자 결정: 제출 빌드는 서두르지 않는다. 외부 생성기·실제 ffmpeg 코덱·독립 한국어 real·DF-Arena 오류 상관을 통과해 성능 근거가 충분할 때만 제작한다.

> 최종 업데이트: 2026-08-31. 이 문서 하나로 다음 세션(콜드 스타트)이 이어받을 수 있게 작성.
> 함께 읽을 것: `docs/RESEARCH.md`(리서치), `docs/PLAN.md`(마스터플랜), `submissions/VERSIONS.md`(제출 버전), 메모리 `dacon-236749-winning-method`.

---

## ★★★ 최우선 (2026-08-31) — 0.8 돌파구 확보, 다음 세션 = 앙상블 제출

**리더보드 실측:** 1위 0.823, top10 0.77+, ~100위 0.693(베이스라인급). **우리 v3=0.7004(~90위). 0.8=top2.**

**이번 세션 핵심 성과 (심층 리서치 + 진단 + 검증):**
1. **대회 성격 규명:** 학습셋 미제공(직접 구축). 테스트=1200개, **"실제 통신 환경"**(전화망/MP3/FLAC/협대역/잡음/음악혼합), 4초~1분.
2. **DF-Arena 약점 진단(로컬 실측):** clean·코덱(MP3/narrowband/μ-law)엔 **완벽 EER 0.0**, XTTS 등 SOTA 클로닝도 clean이면 0.0. **그러나 잡음(SNR10) 0.22 / 전화복합 0.14로 취약.** → 우리 합성 clean 테스트가 쉬웠던 이유. 실제 난이도 = **실환경 열화 + 음악(30%)**.
3. **승리 레시피(ASVspoof2021 DF/ASVspoof5 리서치 확정):** XLS-R+AASIST + **강한 증강**(RawBoost/코덱/협대역/저역FIR/잡음/잔향). 증강만으로 EER 7.69→2.85%.
4. **★★검증 성공:** `scripts/colab_train_robust.py`로 강건 증강 학습 → 열화 홀드아웃에서 **noise EER 0.22→0.027(8배), phone 0.14→0.074(2배), unseen 생성기(Bark) 0.0.** DF-Arena와 **완벽 상호보완**(DF=clean강함, 우리=열화강함) 실증.

**현재 자산:**
- `src/augment.py` — 승리 증강 완비(`default_cascade`: RawBoost+RIR+잡음+전화코덱). ffmpeg/DSP 폴백.
- `scripts/colab_train_robust.py` — 강건 증강 학습+열화검증(검증됨). robust_heads.pt 저장.
- 진단도구: `colab_degradation_test.py`(DF-Arena 열화 EER), `colab_voice_benchmark.py`, `colab_xtts_test.py`.
- `src/data/tts_gen.py` — VITS다국어/SpeechT5(랜덤화자임베딩)/Bark/XttsClone(shim 필요) 생성기.
- **`submit_stable_v3_BEST_0.7004.zip`** = 현재 안정 최고(제출완료·오류없음). = baseline+SONICS음악(0.25DFA+0.45SONICS풀믹스+0.30SONICS스템).
- **`models_robust/robust_heads_v1.pt`(로컬 보존)** = 검증된 강건모델(영어, noise 0.027/phone 0.074 낸 그 모델). backbone=XLS-R-300m+WavLM-base-plus, spec/hid 체크포인트에 포함. **이걸로 바로 앙상블 빌드 가능.**
- 스케일업(한국어+영어) 실행은 VITS-ko 짧은텍스트 엣지케이스로 에러 → **`src/data/tts_gen.py` VitsTTS 가드 수정 완료(내일 재실행하면 됨)**. 실제 잡음(MUSAN)/RIR 추가하면 더 강해짐.
- **모든 Colab 세션 정리됨(2026-08-31 00:21). 내일 새 세션부터 시작.**

## ★★★ 내일 재개 지점 (2026-09-01 마무리) — 여기부터 읽기

**목표: 총점 0.8 (메모리 `dacon-236749-goal`에 고정, 절대 안 낮춤). 현재 최고 v3=0.7004.**

**오늘(8/31~9/1) 한 것:**
1. moonshot v1(frozen 음성융합) 제출 → **0.6823 (실패, v3보다 하락)**. frozen SSL 전이 실패 확인.
2. 심층 리서치 → 승리 레시피 확정: **XLS-R 풀 파인튜닝 + AASIST + BCE + ASVspoof 대규모 데이터** (arXiv 2202.12233, EER 2.85%).
3. 파인튜닝 5회 실패(하이퍼파라미터) → 진짜 원인 = **데이터 250개 과적합**. **ASVspoof 2019 LA 25k**로 해결.
4. **ASVspoof 파인튜닝 성공**: 열화 홀드아웃 EER 0.0(clean/noise/phone), DF-Arena(0.22/0.14) 압도. `models_robust/finetuned_asv.pt`(fp16 604MB, 로컬 보존).
5. **`submit_moonshot_v2.zip`(6.5GB) 완성·제출 중**: v3음악 + VOICE=0.5·DFA+0.5·파인튜닝. 오프라인 로딩·추론 검증 완료.

**★내일 첫 할 일 = moonshot v2 리더보드 점수 확인 → 아래 트리대로:**
```
v2 점수:
├─ 0.75+ (전이 성공!) → 성능 극대화 모드
│    • ASVspoof 25k 전체(N_TRAIN↑) 재학습
│    • 융합 가중치 VOICE_ROBUST_WEIGHT 0.5 스윕(0.3~0.7)
│    • XLS-R + WavLM 2뷰 앙상블
├─ 0.72~0.75 (부분 전이) → 한국어 강화 학습 실행 (준비됨)
└─ 0.70 이하 (전이 약함, moonshot v1 재현) → 한국어가 핵심
     • scripts/colab_finetune_v2_korean.py 실행 (ASVspoof+zeroth-korean)
     • 융합 가중치 낮춰 안전화
```

**내일 바로 실행 가능한 준비물:**
- `scripts/colab_finetune_v2_korean.py` — **한국어 강화 학습**(ASVspoof 영어 + Bingsu/zeroth-korean real→VITS-ko fake, 한국어 홀드아웃 포함). 컴파일 검증됨. 실행법: 아래 "실행 커맨드" 참고.
- `scripts/colab_finetune_asvspoof.py` — ASVspoof 파인튜닝(fp16저장+조기종료). N_TRAIN 늘려 25k 전체 가능.
- `submit_build_moonshot_v2/` — 제출 빌드(파인튜닝 모델 통합 완료). 모델만 교체하면 새 zip.
- `models_robust/finetuned_asv.pt` — 현재 파인튜닝 모델(로컬).

**개선 아이디어(성능↑, 우선순위):**
1. **한국어 데이터** (최우선) — 실제 대회 한국어, v2는 영어만 학습. zeroth-korean + VITS-ko.
2. **경량화 재빌드** — 파인튜닝모델(604MB)에 XLS-R 백본 중복 포함 → `model/xls-r-300m`는 config만 남기면 ~1.2GB 절감(6.5→5.3GB, 업로드 빠름).
3. 융합 가중치 최적화, 2뷰 앙상블, ASVspoof 25k 전체.

**실행 커맨드 패턴(재현):**
```
colab new --gpu L4 -s <name>
colab upload -s <name> /tmp/src.tgz(=tar czf src/) + 학습스크립트
# Popen(start_new_session) 백그라운드 실행 + env(HF_TOKEN, HF_HUB_DISABLE_XET=1)
# result.json 폴링 + colab download로 회수. 모델은 fp16 저장(회수 용이, 1.27GB는 download 실패함)
```

**주의(반복된 함정):**
- 검증은 **열화/한국어 홀드아웃**에서. clean 홀드아웃은 EER~0 착시.
- 큰 체크포인트(>1GB) `colab download` 실패 → **fp16 저장**으로 해결됨.
- Bark TTS 생성 느림 → N_BARK=0.
- **홀드아웃 EER 0.0 ≠ 리더보드 성공** (moonshot v1 전례). 실제 전이는 제출로만 확인.

**2차 평가 문서(수시 갱신 필수):** `docs/REPORT_MODEL.md`(모델 개발 보고서), `docs/REPORT_DATA.md`(학습데이터 구성 보고서). 상위 7팀 선정 기준이므로 실험마다 갱신.

**제출 파일:** 안정=`submit_stable_v3_BEST_0.7004.zip`(백업), 도전=`submit_moonshot_v2.zip`(제출중). 다음=`submit_moonshot_v3.zip`.

---

## ⚙️ 자율 진행 루프 (2026-08-31 저녁, 사용자 부재중)
사용자 지시: "0.8 나올 때까지 멈추지 말고 계속 발전". 제출은 사용자가 함(나는 zip 준비 + 예측). 자율 루프:
1. **파인튜닝(colab_finetune.py) 완주** → 열화 홀드아웃 VOICE-EER 확인. finetuned.pt 로컬 회수.
2. **frozen본 대비 판정:** 파인튜닝 EER이 낮고 특히 clean도 유지되면 실제 전이 기대↑. moonshot(frozen)은 clean 오염이 문제였음.
3. **제출 빌드:** `submit_build_moonshot_v2/` = v3음악 + 파인튜닝 음성모델. VOICE_FAKE는 **파인튜닝 단독** 또는 DF-Arena와 **보수적 융합**(가중치 낮게, moonshot v1 급락 교훈). model.predict(wav) 인터페이스(원본오디오, AASIST). 오류차단(torchvision스텁/matplotlib) 상속. L4 60분 확인.
4. **개선 반복(제출 없이도 가능한 것):** 데이터 확대(N_REAL↑, 생성기 다양성↑, Bark 병목 제거), 에폭↑, AASIST dim↑, RawBoost DF튜닝, WavLM 2뷰. 각 후보를 열화+unseen 홀드아웃으로 사전측정해 최선만 zip.
5. 완성될 때마다 `submit_moonshot_vN.zip` + VERSIONS.md 기록 + 예측점수. 사용자 복귀시 제출.

**★ moonshot v1 완성·제출대기 (2026-08-31):** 루트 `submit_moonshot_v1.zip`(6.3GB). v3 음악 그대로 + **VOICE_FAKE = 0.5·DF-Arena + 0.5·강건모델(XLS-R+WavLM, robust_heads_v1)**. 빌드=`submit_build_moonshot_v1/`(model/에 xls-r-300m+wavlm-base-plus 동봉, robust/robust_heads.pt, srcmod/{features,model_fast,model}.py 절대임포트 수정). **L4 검증완료**: 강건모델 1200개 2.4분(60분 여유), 오프라인 로딩 OK, 오류차단(torchvision스텁+matplotlib만) 완비. 예상 ~0.73(범위 0.70~0.78).

**moonshot v1 점수 나오면 반복 방향:**
- **0.73+ (방향 맞음)** → VOICE_ROBUST_WEIGHT 0.5→0.6/0.7 튜닝, 강건모델 학습 강화(N_REAL↑, 실제 MUSAN 잡음/RIR, 한국어↑, 에폭↑) → moonshot v2.
- **0.70~0.72 (약함)** → 실제 테스트 조건 재진단(한국어 특성? 음악비중? 특정 열화?), 융합가중치 낮춰 안전화.
- **<0.70 (악화)** → 융합이 clean 해침 → weight↓ 또는 조건부 융합(잡음 감지시만 강건모델).

**다음 세션 계획(0.8 등반, 순서대로):**
1. **강건모델 완성·회수:** `colab_train_robust.py` 스케일업 실행(N_REAL≥400, 한국어 포함, 실제 MUSAN 잡음/RIR 추가하면 더 좋음) → `robust_heads.pt` + backbone/spec 저장. 열화 홀드아웃 EER 확인.
2. **★앙상블 제출 빌드(`submit_build_moonshot_v1/`):** v3 빌드에 우리 강건모델(XLS-R-300m + WavLM-base-plus + robust_heads + `src/features.py`/`model_fast.py`) 동봉. baseline script.py의 voice 경로에서 `VOICE_FAKE = 0.5·DF_Arena + 0.5·우리모델(분리된 voice stem에 XLS-R/WavLM)`. 번들 ~6.6GB. **torchvision 스텁·requirements=matplotlib만 등 오류차단 필수(메모리 `dacon-236749-submit-env`).** 추론시간 60분 확인.
3. **L4(대회환경 동일)서 오프라인 검증** → `submit_moonshot_v1.zip` 제출 → **리더보드 실측**(유일한 진짜 검증).
4. **반복:** 피드백으로 융합가중치·데이터확대(실제 잡음/RIR, 생성기 다양성)·SSL 파인튜닝 격상. 음악축은 SONICS 유지+노래딥페이크 추가 검토.

**주의사항:**
- **검증은 반드시 열화/unseen 홀드아웃**에서. clean 홀드아웃은 전부 EER~0 착시(반복된 실수).
- Colab 무료 세션은 fleurs 로딩(느림)·긴 작업 중 회수됨. **Colab Pro 결제됨** → L4(23.7GB, 대회환경 동일) 안정 사용 가능. 세션 죽으면 `colab download`로 회수, `Popen(start_new_session)`+result.json 폴링 패턴 사용.
- **다음 세션부터 colab-mcp 사용 예정**(`.mcp.json` 준비됨). Claude Code 재시작 시 로드, 브라우저에 Colab 노트북 하나 열어 연결 필요. 긴 GPU잡은 CLI 병행 유용.
- HF 토큰은 env로만(대회 후 폐기).

---

## ★ 최신 제출 상태 (2026-08-30) — 반드시 먼저 읽기

- **베이스라인**: 총점 **0.6909** (ADS 0.6578 / CPS 0.9893), 22분. 안전망.
- **v1 제출 → 실행 에러(실패)**: `OSError: Could not load libtorchaudio.so` at line 20 (`import torchaudio`). **원인**: v1의 `requirements.txt`에 넣은 `timm==1.0.28`/`fvcore`를 pip이 설치하며 torch/torchvision을 업그레이드 → 사전설치 torchaudio와 ABI 불일치. 베이스라인 requirements는 `matplotlib==3.9.2` 한 줄뿐.
- **v2 1차 제출 → 또 실행 에러(실패)**: `ModuleNotFoundError: No module named 'torchvision'` at line 497. **진전**: torchaudio 문제는 해결돼 스크립트 끝(SONICS 경로)까지 실행됨. 원인: 동봉 timm의 `timm.layers`(create_norm.py/norm_act.py)가 **가드 없이** `from torchvision.ops.misc import FrozenBatchNorm2d`를 하고, `import timm`이 timm.models/timm.data까지 끌어 `torchvision.datasets/transforms`도 참조 → **Dacon 환경엔 torchvision이 없음**. (내 최초 "검증"은 폐기된 `find_module` API를 쓴 차단기라 실제론 로컬 torchvision이 로드된 거짓 통과였음.)
- **v2 최종 수정 (루트 `submit_v2.zip`, 재검증 완료·제출 대기)**: `vendor/torchvision/` = **자가충족 스텁**(MetaPathFinder가 `torchvision.*` 서브모듈을 온-디맨드 생성, 속성은 permissive 더미; 유일하게 실체화될 수 있는 `ops.misc.FrozenBatchNorm2d`만 실제 구현). 우리는 이미지 모델 경로를 안 쓰므로 torchvision.* 은 "존재"만 하면 됨. **검증(건전함)**: (a) 로컬에서 스텁이 실제 사용됨을 `torchvision.__version__=="0.0.0-stub"`로 단언 + SONICS forward OK, (b) **Colab CPU(Linux, torch 2.11, py3.13)에서 실제 torchvision 제거 후 스텁으로 SONICS 로드+forward 성공**(사인 0.97/노이즈 0.24/무음 0.10로 판별력도 확인). timm은 여전히 `vendor/timm/` 동봉, requirements=matplotlib만.
- **교훈(중요, 2건)**: (1) Dacon torch/torchaudio는 **절대 pip으로 건드리지 말 것** — 새 순수파이썬 의존성은 vendoring+sys.path. (2) Dacon 환경엔 **torchvision도 없음** — timm 계열은 torchvision을 가드 없이 import하므로 **torchvision 스텁 동봉 필수**. 컴파일 확장이 실제로 실행에 필요하면 그 기능을 피해 설계.
- **남은 제출 슬롯**: 오늘 3회 중 **2회 사용(v1·v2 1차 실패)**, **1회 남음**.
- **★ 업로드 대상 = 루트 `submit_v3.zip`** (사용자가 외부에서 나중에 업로드 예정): v2 인프라(timm+torchvision 스텁 동봉) 위에 **음악 축 강건 앙상블**을 얹은 최종본. `MUSIC_FAKE = 0.25·DFA(반주) + 0.45·SONICS(풀믹스) + 0.30·SONICS(반주)`. FILE/VOICE/presence는 baseline 바이트 동일(검증 없이 70% 축 도박 안 함). **Colab Linux(torchvision 실제 제거)에서 실함수 호출로 검증 통과**. 예상 ~0.71(범위 0.68~0.74). 상세 `submissions/VERSIONS.md`.
- **v3 이후(다음 세션)**: (1) v3 점수 받으면 SONICS 방향/가중치 확정, (2) **GPU 확보 시 = 진짜 1등 레버**: FILE/VOICE(70%)를 매칭페어 학습 앙상블로 개선. 후보 v4: 풀믹스 가중↑ 또는 2차 음성 스푸프 검출기 앙상블(라벨셋 검증 필요).

---

## 0. 한눈에 보는 현재 상태

- **단계**: Phase A(골격) 완료 → **Phase B 진행 중**. Colab 실행 검증 완료, **데이터 재합성 엔진 검증 완료**.
- **검증된 마일스톤(2026-08-29 세션2)**:
  - Colab T4에서 **DF-Arena-1B + PANNs 실제 로드·추론 성공**(spoof_prob/presence 정상). 단 DF-Arena 4.6GB 무인증 HF 다운로드가 느려 `colab exec` 응답 타임아웃 발생(커널은 완료) → 향후 HF_TOKEN 설정 또는 로컬 가중치 업로드 권장.
  - **재합성 매칭 페어 엔진 검증**: real 음성→EnCodec 재합성 fake, **14x 실시간**(T4), 매칭 페어 확인(길이 동일·상관0.84·아티팩트 존재). = 편향 없는 학습데이터의 핵심 엔진 확보.
- **전략 확정(사용자 질문 반영)**: DF-Arena는 "되는 걸 확인한 **기준선/앙상블 후보**"일 뿐 의존 안 함. unseen 대회라 단일 최강 모델 없음 → **데이터 + 음악 경로(MERT) + 융합 + 앙상블**이 승부. 모든 후보는 로컬 unseen holdout으로 측정해 이기는 것만 채택.
- **첫 종단 학습 성공(세션2, 검증됨)**: fleurs-ko 220개 → EnCodec 재합성 매칭페어 학습 → **학습에 없던 Griffin-Lim(생성기 LOO)** 탐지. 4에폭에 unseen **FILE-EER 0.423→0.244, VOICE-EER 0.265→0.153** 하락. ⇒ 매칭페어+5출력 모델이 일반화 가능한 생성흔적을 학습함을 실측 입증. 소규모라 노이즈 크고 헤드룸 큼(음악/presence 미포함, 2계열, 4에폭). 파이프라인(데이터→학습→unseen평가) 전 구간 동작 확인. scripts/colab_train_run.py.
  - **알려진 개선점**: (a) 체크포인트가 frozen SSL까지 저장(~1.2GB) → trainable 헤드만 저장하도록 개선, (b) Griffin-Lim은 CPU 병목(클립 5s 트림·n_iter16으로 완화), (c) 실 unseen(현대 TTS)은 더 어려움 — 생성기 다양성 확대 필요.
- **전체 5-출력 학습 성공(세션2, 음악 포함)**: fleurs-ko 음성 + GTZAN 음악 + 재합성(encodec/griffinlim) + 믹싱 → 5출력 학습, unseen=griffinlim LOO. 최종: **FILE-EER 0.290, VOICE-EER 0.270, MUSIC-EER 0.260, VP-AUC 0.992, MP-AUC 0.996, final~0.750**. scripts/colab_train_full.py.
  - **핵심**: presence(CPS 10%)가 전용 모델 없이도 **AUC 0.99+ 거의 해결**(저비용 10점 사실상 확보). 음악(27%)·성분 전 축이 처음으로 종단 학습·측정됨.
  - **해석**: fake EER 0.26~0.29는 초기 단계(소규모·frozen·5에폭·재합성만). 경쟁수준(<0.05)까지 헤드룸 큼 → 다음: 생성기 다양성(TTS/VC/AI음악), 음악 브랜치(MERT), 더 긴 학습, DF-Arena 앙상블.
  - **워크플로 교훈**: 장시간 `colab exec`는 응답 타임아웃 발생(커널은 완료) → 결과를 **result.json로 저장**하고 폴링/다운로드로 회수하도록 스크립트 개선 필요. 커널 변수(`m`) 회수로 지표 복구 가능.
- **8에폭 안정 런 성공(세션3, robust 워크플로 확립)**: nohup 백그라운드 잡 + result.json 로컬 보존 폴러로 세션 죽음/타임아웃에 견고. MusicGen은 T4 OOM/세션회수 유발 → 학습과 분리(try/except). 결과(unseen griffinlim LOO, 8ep):
  - **FILE-EER 0.29→0.13, VOICE-EER 0.27→0.10** (에폭 늘려 크게 개선), presence AUC 0.98~0.99 유지.
  - **MUSIC-EER 0.33에서 정체(약점)** — 재합성 음악 + speech SSL 한계. ⇒ **전용 음악 브랜치(MERT) + 진짜 AI음악** 필요 확정.
  - run 기록: `_workspace/runs/run_8ep_resynth_*.json`, 잡: `scripts/colab_train_music.py`(nohup+result.json 패턴).
- **robust Colab 실행 패턴(확립)**: `colab new` → upload src.tgz + job.py → console로 `HF_TOKEN=.. nohup python -u job.py > job.log &` → 백그라운드 폴러가 result.json을 로컬 저장·done 감지. 무거운 생성은 try/except로 분리. musicgen batch≤4.
- **MERT 음악 브랜치 — 로드는 성공, 학습은 너무 느림(중요 발견, 세션4)**: `m-a-p/MERT-v1-330M`가 우리 SSLFrontend(expected_sr=24k 리샘플 + trust_remote_code, nnAudio 설치)로 **정상 로드됨**(music_branch_error: none). **그러나 매 학습 스텝마다 MERT forward(24kHz+CQT)를 돌려서 에폭당 ~20분**(기존 55초 대비) → T4에서 8에폭 비현실적. 중단.
  - **근본 해법 = 프론즌 SSL 특징 사전계산·캐시(NEXT-우선)**: XLS-R·MERT·DF-Arena 모두 frozen이므로, 각 클립의 특징을 **1회 추출→디스크 캐시**한 뒤 경량 백엔드+헤드만 학습하면 **10~50x 가속 + MERT·앙상블·다백본 비교가 값싸짐**. 설계 옵션: (a) 레이어별 mean/std 풀링 벡터(n_layers,H)만 캐시(소형, 학습형 레이어가중+MLP 헤드) — 시퀀스/graph attention 포기하지만 발화단위 탐지엔 강력·표준, (b) 고정 융합 시퀀스 캐시. **(a) 권장** — src/features.py로 구현, dataset이 raw 오디오 대신 캐시 특징 서빙.
  - **대안**: MERT-v1-95M(3.5x 소형)로 축소, 또는 음악은 MERT 대신 경량 CQT-CNN(보코더 아티팩트 헤드)로. 하지만 특징캐시가 XLS-R 포함 전체를 가속하므로 1순위.
  - 코드 상태: src/model.py에 MERT 지원 추가됨(expected_sr 리샘플, trust_remote_code, encoder 없는 모델 대응). scripts/colab_train_music.py에 MUSIC_BACKBONE env + 폴백.
- **★ 특징 캐시 빠른 학습 = 돌파구(세션5, 최고 성과)**: `src/features.py`(레이어별 mean⊕std 풀링 특징 1회 추출) + `src/model_fast.py`(FastMultiTask, 학습형 레이어가중+MLP+OC/BCE, 499K파라미터) + `scripts/colab_train_fast.py`. XLS-R(음성)+MERT(음악) 특징 1회 추출 후 헤드만 학습.
  - **40에폭 학습이 6초**(기존 MERT 20분/에폭 → 특징추출 1회 몇분 + 학습 초단위). ~200x 가속. **MERT·앙상블·다백본 비교가 값싸짐** = 이 대회 최대 엔지니어링 개선.
  - **MERT 브랜치가 MUSIC-EER 대폭 개선: 0.33 → 0.096**(ep20). 우리 최대 약점/edge(음악 27%) 공략 성공.
  - **최고(ep20, unseen griffinlim)**: FILE-EER **0.075**, VOICE-EER **0.034**, MUSIC-EER **0.096**, VP/MP-AUC 0.99+. 가중EER ≈ 0.073(기존 0.18 → 크게 개선). run: `_workspace/runs/run_fast_mert_*.json`.
  - **관찰**: ep20 이후 과적합 wobble → 정칙화/데이터 확대 필요. 여전히 "쉬운" holdout(griffinlim)이라 실제 생성기는 더 어려움 — 하지만 궤적·방법이 옳음을 강하게 입증.
  - **다음(NEXT 갱신)**: 이 빠른 경로 위에서 (1) 실제 생성기 다양성(TTS/VC/AI음악) 데이터 확대, (2) 이종 백본 앙상블(XLS-R+WavLM+MERT+DF-Arena, 전부 특징캐시로 값쌈), (3) 정칙화·더 큰 데이터, (4) 실제 제출.
- **★ 이종 백본 앙상블(세션6) — 또 개선**: `src/model_fast.py` 다중 speech 백본 지원(mean 융합) + dropout. **XLS-R + WavLM(이종 speech) + MERT(음악)**, 데이터 확대(240음성/160음악/300믹스), wd 5e-4.
  - **최고(ep36, unseen griffinlim)**: FILE-EER **0.071**, VOICE-EER **0.035**, MUSIC-EER **0.049**, VP/MP-AUC 0.99+/1.00. 가중EER ≈ **0.057**. (단일 XLS-R+MERT 대비 MUSIC 0.096→0.049로 반감, 과적합 wobble도 감소.)
  - 학습 7초(특징캐시 유지). run: `_workspace/runs/run_ensemble_*.json`.
  - 진척 요약: 가중EER **0.18(세션2) → 0.073(캐시+MERT) → 0.057(이종앙상블)**. 3축 모두 EER<0.08, 음성·음악<0.05. **방법·궤적 강하게 검증.** 단 여전히 쉬운 holdout(griffinlim)·재합성 fake·소규모·미제출.
  - **NEXT**: (1) 실제 생성기(TTS/VC/진짜 AI음악)로 holdout 난이도↑ & 일반화 실검증, (2) DF-Arena를 앙상블 특징에 추가, (3) 데이터 규모↑, (4) 실제 제출로 리더보드 좌표.
- **★ 현실 점검(세션7) — 실제 AI음악 홀드아웃**: MusicGen(진짜 AI음악) 40개를 **val 전용 홀드아웃**으로 추가(batch4, 안정). 재합성(encodec/griffinlim)으로만 학습한 음악 탐지기를 실제 AI음악으로 테스트.
  - **결과(best ep39)**: FILE 0.075, VOICE **0.047**, **MUSIC 0.164**(← griffinlim만일 때 0.049에서 3배↑), presence 0.99+. 가중EER ≈ **0.096**(쉬운 holdout 0.057보다 현실적).
  - **핵심 발견(정직)**: **재합성 음악 fake로는 실제 AI음악(MusicGen) 탐지가 잘 일반화되지 않음**(MUSIC-EER 0.16). 이전 0.049는 쉬운 holdout이 부풀린 값. **음악 축엔 진짜 AI음악 생성기(MusicGen/ACE-Step/Suno류)를 학습 데이터에 반드시 넣어야 함**이 실측 확정.
  - 반면 **음성·존재는 견고**(VOICE-EER 0.02~0.05, presence 0.99+) — 재합성 음성 fake는 잘 전이됨.
  - run: `_workspace/runs/run_musicgen_holdout_*.json`. **NEXT 최우선 = MusicGen/ACE-Step 등 실제 AI음악을 학습셋에 투입**(현재 val-only → train+val로), + 다양한 AI음악 생성기로 계열 확대.
- **★ 처방 확인(세션8) — 실제 AI음악을 학습에 투입**: MusicGen 100개(≈70 train / 30 val)로 실제 AI음악을 학습셋에 넣고 재측정.
  - **결과(best ep36)**: FILE 0.071, VOICE 0.033, **MUSIC 0.097**(← val-only 0.164에서 절반으로), presence 0.99+. 가중EER ≈ 0.071.
  - **확인된 처방**: **실제 AI음악을 학습에 넣으면 음악 병목이 절반으로 뚫린다.** 재합성만으론 0.16 → 실제 AI음악 투입 0.09. 음악 축(27%)엔 진짜 AI음악 생성기가 필수임을 실측 확정.
  - **정직한 유의**: 이 0.09는 train/val 모두 MusicGen이라 **부분적으로 in-distribution**(같은 생성기). 진짜 unseen AI음악(다른 생성기 예: ACE-Step으로 val)은 더 높을 것. → **NEXT: 2번째 AI음악 생성기(ACE-Step/Stable Audio Open)로 진짜 unseen 음악 검증 + 계열 확대**.
  - run: `_workspace/runs/run_train_musicgen_*.json`. 워크플로 유의: 세션 재시작으로 폴러가 끊겨도 nohup 잡은 살아있음 → 라이브 세션 재조회로 회수 가능(확인됨).
- **대회**: 데이콘 236749. **5-출력 멀티태스크**(FILE/VOICE/MUSIC_FAKE + VOICE/MUSIC_PRESENT). 평가 `0.9×ADS(EER)+0.1×CPS(AUC)`. 실효가중치 **FILE 45 / MUSIC 27 / VOICE 18 / 존재 10**. 코드제출·오프라인·L4 22GB·추론60분. 리더보드 마감 **09-29**, 2차(코드+HWP 2종) **10-05**.
- **컴퓨트**: Google **Colab CLI**로 이 터미널에서 직접 구동 가능. 인증 완료(eurochoic@gmail.com). **T4(15.6GB)만 사용 가능**(L4/A100 권한 없음). T4로 충분함(아래 벤치).
- **최선 전략(확정)**: 밑바닥 학습 X. **DF-Arena-1B(제공된 강한 anti-spoofing) 재활용 + 음악 전용 탐지기(우리 edge) + PANNs/Silero presence + 학습된 융합 + 앙상블.**

---

## 1. 실행 환경 — 콜드 스타트에서 이것부터

### Colab CLI
- 설치됨: `~/.local/bin/colab` (`pip install google-colab-cli`). PATH 추가: `export PATH="$HOME/.local/bin:$PATH"`.
- 사용법 전체: `colab skill` (번들 가이드). 핵심:
  - `colab run --gpu T4 script.py` = VM 할당→실행→**자동 정리**(과금 VM 안 남음). 상태 유지 안 됨.
  - `colab new -s dv --gpu T4` = 지속 세션(상태 유지, **반드시 `colab stop -s dv`로 종료**).
  - `colab exec -s dv -f script.py` / `colab upload -s dv LOCAL REMOTE` / `colab download` / `colab install -s dv pkg`.
  - **L4/A100은 이 계정에서 400 거부** → `--gpu T4`만.
- **인증**: oauth2, 이미 됨. 만료 시(콜드 세션에서 401/403) `colab whoami`로 확인, 필요시 사용자가 브라우저 재인증. `colab drivemount`/`colab auth`는 TTY 필요(에이전트가 직접 실행 불가 — 사용자가 `!` 로).
- **주의**: Colab 기본 이미지에 torch 2.11+cu128, transformers 5.15.1, librosa/soundfile/torchaudio/sklearn/pandas/numpy/yaml **사전설치**. **demucs·panns_inference는 없음** → `colab install`로 설치. HF_TOKEN 미설정(무인증 다운로드는 되지만 느림/레이트리밋 — 필요시 설정).

### T4 벤치마크 (검증됨, scripts/colab_ssl_check.py)
- XLS-R-300M frozen + 멀티태스크 헤드: **bs=24 → 3.5GB VRAM**(여유 큼), 학습 스텝 ~0.05s.
- 추론: **1200파일 2400 forward ≈ 1.6분** → 60분 예산 압도적 여유. 1B(DF-Arena)도 ~5분 예상.
- 결론: **frozen SSL 학습·추론 모두 T4로 충분.** VRAM·시간 문제 없음.

---

## 2. 확정 사실 (근거 문서 포인터)

- **제출 규격**(`_workspace/00_input/baseline_analysis.md`): submit.zip = `script.py` + `model/{df_arena_1b,htdemucs,panns}` + `data/{test,sample_submission.csv}` → `output/submission.csv`. 컬럼 `ID,FILE_FAKE_PROB,VOICE_FAKE_PROB,MUSIC_FAKE_PROB,VOICE_PRESENT_PROB,MUSIC_PRESENT_PROB`. **ID=파일stem**(예 `TEST_0000`, 평가셋 TEST_0000~1199 추정), utf-8-sig 읽기/utf-8 쓰기. 세그먼트 **64,600(4.04s) max**. 무음 RMS<1e-5→fake 0. 오프라인(`HF_HUB_OFFLINE=1`).
- **베이스라인**(무학습): PANNs Cnn14(존재) + HTDemucs(분리) + **DF-Arena-1B**(vocals→VOICE_FAKE, accompaniment→MUSIC_FAKE) + `FILE=max(VP×VF, MP×MF)`.
- **DF-Arena-1B** = XLS-R-1B + Conformer, label **spoof=0/bonafide=1**, batch=1. 학습셋: ASVspoof/CodecFake/DFADD/**CtrSVDD(가창)**/SpoofCeleb/MLAAD/**EnvSDD**. **AI 음악(Suno/MusicGen) 미학습 ⇒ MUSIC_FAKE(27%)가 우리 최대 edge.** VOICE는 이미 강함(ITW 0.91% EER, 수확체감). 라이선스=비상업(RAPTOR arXiv 2603.06164 인용 필수).
- **presence 클래스**(component_labels.json): **가창(Singing/Rapping/Synthetic singing)=VOICE**, 악기/장르/반주=MUSIC.

### 에셋 위치
- `~/Downloads/open/` = 대회 데이터(해제됨). `baseline_submit.zip`(4.3GB, DF-Arena 4.6GB 포함)은 여기 그대로.
- 프로젝트 `data/sample_submission.csv`, `data/test/TEST_000{0,1,2}.wav`(dummy) 복사됨.
- 베이스라인 코드(가중치 제외) → `_workspace/00_input/baseline_submit_code/`.
- DF-Arena/htdemucs/PANNs는 Colab에서 HF로 재다운로드 권장(로컬 4.6GB 업로드보다 빠름). DF-Arena HF: `Speech-Arena-2025/DF_Arena_1B_V_1`(trust_remote_code).

---

## 3. 코드 파일 맵 (현재 상태)

| 파일 | 상태 | 내용 |
|---|---|---|
| `src/model.py` | ✅ 재설계·검증 | `DeepvoiceMultiTask`: 공유 SSL+AASIST-lite → 5헤드(OC-Softmax fake ×3, BCE presence ×2) + 음악 브랜치 자리(music_hf_id, 기본 placeholder). `hf_id="stub"` 오프라인 스모크. `forward(wav,targets)→{5확률,loss,emb}`, `predict()`. |
| `src/infer.py` | ✅ 재작성·검증 | 확정 제출 규격 파이프라인. `MultiTaskScorer`(세그먼트 max, 무음 게이트), stub/ckpt scorer. `python3 -m src.infer --stub --device cpu` → 유효 submission.csv. |
| `src/dataset.py` | ✅ 확장·검증 | 성분 라벨(`has_voice,has_music,voice_fake,music_fake`) + 마스크 collate. 누락 컬럼 기본값. `split_leave_one_generator`. |
| `src/train.py` | ✅ 확장·검증 | 멀티태스크 마스킹 손실 + 성분조건부 EER + 최종점수 추정. `--selftest`(오프라인 지표검증). `evaluate()`. |
| `src/augment.py` | (기존) | 전화망 코덱/RIR/노이즈/RawBoost 캐스케이드. real/fake 대칭 적용 원칙. |
| `src/separation.py` | (기존) | Demucs 폴백 계약. music-present 게이팅 연동 예정. |
| `configs/base.yaml` | ✅ 갱신 | 멀티태스크·음악브랜치(music_backbone)·게이팅·fp16 키. |
| `src/data/resynth.py` | ✅ 검증 | 재합성 매칭 페어 생성기(EncodecResynth 검증, DACResynth 옵션). real→코덱→fake, 내용보존. |
| `src/data/mix.py` | ✅ | 프로그램 믹싱 + 5-출력 라벨 로직(`label_row`, `COMPOSITION_CASES` 8케이스). |
| `src/data/build_dataset.py` | ✅ | 오케스트레이터: 매칭페어 + 믹스 → manifest(성분라벨). `build(real_voice, real_music, generators, out_dir, n_mix)`. |
| `scripts/colab_probe.py` | ✅ | Colab 환경 프로브. |
| `scripts/colab_ssl_check.py` | ✅ | T4 실 SSL 학습/추론 벤치. |
| `scripts/colab_realmodels_test.py` | ✅ | DF-Arena+PANNs 실모델 로드/추론 검증. |
| `scripts/colab_datagen.py` | ✅ | 재합성 매칭페어 데이터 생성 검증(librispeech dummy→encodec). |

**검증 완료(오프라인)**: 5-출력 forward/backward, 제출 포맷(dummy→submission.csv), dataset→collate→loss→evaluate 통합, 지표 자가검증, **T4 실 SSL 학습/추론**.

---

## 4. 다음 단계 (우선순위·구체 명령) — 여기서 이어서

> 원칙: DF-Arena 재활용 + 음악 edge + presence 조기확보 + 데이터 구축(최대 레버). 모든 Colab 실행은 `colab run`(자동정리) 우선, 지속 세션 쓰면 반드시 stop.

### NEXT-1. presence 실모델 통합 (저비용 10점, Task #5)
- `src/infer.py`에 `HybridScorer` 추가: PANNs Cnn14로 VOICE/MUSIC_PRESENT(component_labels.json 그룹 max), Silero-VAD로 VOICE 보강. 가중치는 open.zip `model/panns/`에 있음(Colab 업로드 또는 HF).
- Colab: `colab install -s dv panns_inference` 후 검증.

### NEXT-2. 실제 최선 추론 시스템 조립 + 첫 제출물 (Colab)
- DF-Arena-1B(HF `Speech-Arena-2025/DF_Arena_1B_V_1`, trust_remote_code) 로드 → VOICE_FAKE/FILE.
- 초기 MUSIC_FAKE는 DF-Arena(accompaniment)로 두되(베이스라인 동급), 이후 음악 브랜치로 교체.
- FILE 융합: baseline `max(VP×VF,MP×MF)` → 이후 학습된 로지스틱.
- 산출물 = submit.zip 형태로 패키징(가중치 동봉, HF_HUB_OFFLINE). L4 없으니 T4로 시간 리허설(여유 확인됨).
- **참고**: 사용자가 `baseline_submit.zip`을 데이콘에 그대로 제출하면 **기준 리더보드 점수**를 즉시 얻음(우리 개선의 기준선).

### NEXT-3. 데이터 구축 파이프라인 (가장 큰 레버, Phase B) — docs/PLAN.md §3 + docs/RESEARCH.md
- 재료: real 음성(KsponSpeech/Zeroth/CommonVoice-ko), real 음악(FMA/MUSDB/Jamendo), 공개 fake(MLAAD/SpeechFake/CodecFake/SONICS/FakeMusicCaps).
- 생성: **재합성(EnCodec/DAC/HiFi-GAN/BigVGAN)으로 완벽 매칭 페어** 먼저(최고 ROI) → TTS/VC(CosyVoice2/F5/GPT-SoVITS/kNN-VC) → **AI 음악(MusicGen/ACE-Step/Stable Audio Open)**.
- **핵심: 프로그램 합성 믹싱**으로 5-출력 라벨 자동생성(docs/PLAN 표: 진짜/가짜 음성 × 진짜/가짜 음악 → has_voice/has_music/voice_fake/music_fake/file_fake). `src/dataset.py`가 이 라벨을 읽음.
- 편향 제거: real/fake에 동일 후처리(코덱/잡음/길이/볼륨). 무음 shortcut 제거.
- manifest 스키마: `path,label,has_voice,has_music,voice_fake,music_fake,source,generator,orig_id,lang,sr,dur,codec,split,notes`.
- 생성기별 격리 환경(Colab 노트북/venv), 산출물 → `data/generated/<gen>/`.

### NEXT-4. 음악 전용 브랜치 (MUSIC_FAKE 27%, 우리 최대 edge)
- MERT(`m-a-p/MERT-v1-330M`) + 보코더-아티팩트 헤드(고주파/CQT). `configs/base.yaml`의 `music_backbone`에 연결(model.py가 이미 지원).
- 학습셋: SONICS/FakeMusicCaps + 자체 TTM + real 음악 매칭. 생성기 LOO 검증.

### NEXT-5. 학습·튜닝·앙상블 (Phase C~D)
- 데이터 생기면 `python -m src.train --config configs/base.yaml`(Colab). SSL 특징 사전계산·캐시로 가속. checkpoint/resume(세션 끊김 대비, Drive 또는 `colab download`).
- unseen(생성기 LOO) 지표 1순위. LoRA+MLDG, 레이어-어텐션 융합, QAMO A/B. DF-Arena와 앙상블 + BOSARIS 융합.

### NEXT-6. 2차 보고서 2종 (70점, 병행)
- 학습데이터 구성 보고서(Datasheets 7축 + 편향 감사 통계 + 라이선스표) / 모델개발 보고서(가중치분해 근거 + ablation unseen EER + 라이선스). 결정 시마다 `_workspace/`에 실시간 기록.

---

## 5. 열린 결정/리스크
- 음악 축 데이터 희소 → 자체 TTM 생성으로 보강(Apache 라이선스 우선).
- Colab 세션 끊김 → checkpoint/resume, Drive 영속성(단 drivemount는 사용자 TTY 필요).
- HF_TOKEN 미설정 → 대용량 반복 다운로드 느림. 필요시 사용자 토큰.
- 제출 예산 1일 3회 → 큰 가설만. 로컬 unseen ↔ LB 상관 모니터링.

## 6. 재개 체크리스트 (다음 세션 시작 시)
1. `export PATH="$HOME/.local/bin:$PATH"; colab whoami` (인증 확인, 만료시 사용자 재인증).
2. 이 문서 + `docs/PLAN.md` §4 로드맵 + `_workspace/00_input/baseline_analysis.md` 재확인.
3. NEXT-1(presence) 또는 NEXT-3(데이터)부터. 추천: presence 실모델 → 실 추론 시스템 조립 → 데이터.
4. Colab 작업은 `colab run`(자동정리) 우선. 지속세션은 끝나면 `colab stop`.

## L7 완성 (2026-09-13 ~23:50)
- `submit_L7.zip` 5.22GB, SHA256 `99ad32775ce21f55ca1a99b98e2280fca0d55d8857042547080bcfc34f563e31`
- 풀데이터: 1810클립 → 4012 stems (st 1810 + vst 1111 + degraded), fake 2680 / real 1332 균형
- 3-seed MERT 헤드, inner-val EER 0.1389 (L6-partial 0.1514)
- Colab T4(`dv_l7`)에서 학습 — split 업로드(9조각) 후 재조립
- **치명 발견: submit_L6.zip에 mert330m_fp16.pt 백본 미포함 → 추론 시 MERT 경로 사일런트 비활성(mert_ok=False). 0.7085는 MERT 없는 패키지의 점수일 가능성 큼.** 향후 빌드 시 `unzip -l | grep mert330m` 필수 체크.
- L7은 백본+3헤드+specs 완전 포함 확인済. floor=L5 0.7575.
