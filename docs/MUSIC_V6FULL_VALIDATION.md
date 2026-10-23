# MERT v6 full-mix 제출 검증 — 2026-09-08

## 제출 결과 및 판정 정정

제출 85332 (2026-09-08 20:14:54): 총점 0.7114110688, ADS 0.680531746, CPS 0.9893249735, 소요 24분 19초. v4 대비 -0.0340071428로 채택을 취소한다. v4=0.7454182116을 최고로 유지한다. 아래는 제출 전 판단의 역사적 기록이다.

추가 감사에서 `colab_validate_music_views_fusion.py`가 full feature로만 헤드를 학습하고 epoch도 full feature로 선택한 뒤, 같은 헤드를 full/stem에 평가함을 확인했다. seed 반복도 같은 로직이다. 따라서 12/12 및 bootstrap 구간은 그 제한된 비교에서의 결과이며, view별 최적 학습 모델 비교 또는 배포 v4/v6 전체 모델 비교를 의미하지 않는다. 배포 head smoke는 유한 출력 확인일 뿐 성능 검증이 아니었다.

ADS만으로 MUSIC와 FILE 중 어느 축이 얼마나 악화했는지 분해할 수 없다. 음성 혼입, 생성기/real 출처 차이, head 및 전처리 차이를 별도 검증해야 한다. 다음 실험은 기존 학습 원곡과 겹치지 않는 혼합 평가셋에 실제 제출 v4/v6의 모든 점수 경로를 적용하고, component별 EER과 공식 가중 점수를 기록하는 것으로 시작한다.

## 결론

현재 최고 `submit_trackB_mert_v4.zip`의 모델과 앙상블 가중치는 그대로 두고, MERT 입력만 Demucs music stem에서 분리 전 full-mix로 바꾼 `submit_trackB_mert_v6full.zip`을 다음 제출 후보로 채택한다.

이 결정은 점수 상승을 보장하지 않는다. 오프라인 검증은 MUSIC 단독 screening이며, 대회의 혼합 성분 사례와 FILE_FAKE까지 완전히 재현하지 못한다. 실제 리더보드 결과가 최종 판정이다.

## 누수 수정 검증

- real 600 clips를 원곡 200개 source group으로 복원했다.
- outer train/test와 inner train/calibration/validation을 source group 기준으로 분리했다.
- real source overlap: 0.
- fake generator holdout: AudioLDM1, AudioLDM2, MusicGen, StableAudio.
- full view는 제출 경로와 같이 Demucs voice+music reconstruction을 사용했다.
- 분리 실패, 무음, 읽기 오류는 원본 폴백 없이 fatal 처리했다.

## 결과

MERT full-mix macro EER 대 stem:

- seed 0: 0.1528 vs 0.1843
- seed 1: 0.1591 vs 0.1895
- seed 2: 0.1578 vs 0.1781

full-mix는 3개 seed의 4개 generator holdout 모두에서 stem보다 낮은 EER을 기록했다(12/12). seed 0의 source-cluster bootstrap 1,000회에서 full-minus-stem macro EER 차이의 95% 구간은 `[-0.05945, -0.00825]`였다. 이는 탐색적 구간이며 다중 후보 보정은 하지 않았다.

SONICS blend와 noisy-OR는 이 검증에서 개선되지 않아 채택하지 않았다. 배포된 MERT head도 캐시된 full/stem feature에 대해 finite probability를 출력하는 smoke test를 통과했고, v4 ZIP 내부 head와 로컬 head가 byte-identical임을 확인했다.

## 제출 파일

- 파일: `submit_trackB_mert_v6full.zip`
- 크기: 5,244,319,624 bytes
- SHA-256: `549b1eaeb7a7a96d424200fa63442a7cf92f67dc0f1c5512a6d6019ab4d10669`
- v4 대비 ZIP member 변경: `script.py`, `model/MODEL_INFO.txt`만 변경
- 실행 코드의 유일한 의미 변화: `predict_mert(..., music_audio, ...)` → `predict_mert(..., full_mix, ...)`
- ZIP CRC, Python compile, member 비교 통과

## 제출 후 판정

- v6full > 0.7454182116: 새 최고로 채택하고, 다음 단계에서 실제 혼합 성분 검증을 만든 뒤 보수적 full/stem calibration을 검토한다.
- v6full <= 0.7454182116: v4를 계속 최고로 유지한다. full-mix의 오프라인 MUSIC 개선이 대회 FILE/혼합 분포로 전이되지 않은 것으로 보고, 가중치 미세조정보다 혼합 성분 검증셋 구축을 우선한다.

원시 결과는 `_workspace/music_clean_results/`, 검증 코드는 `scripts/colab_validate_music_views_fusion.py`, 반복 seed 코드는 `scripts/colab_repeat_music_clean_heads.py`, bootstrap 코드는 `scripts/analyze_music_paired.py`에 보존했다.
