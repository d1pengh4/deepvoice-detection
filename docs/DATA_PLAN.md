# 학습데이터 구성 계획 (DATA_PLAN)

> 2차 평가 항목인 "학습데이터 구성 보고서"의 초안이자 실제 파이프라인 설계.
> 원칙: **생성기 다양성 최대화 + real/fake 비생성 조건 일치 + 도메인(한국어·전화망) 정합.**

## 0. 라벨 정의
- `real (0)`: 사람이 실제 발화/연주한 원본
- `fake (1)`: TTS/VC/보코더/뉴럴코덱 등으로 생성·재합성·변조된 오디오

## 1. Real 수집 소스 (라이선스 확인 필수)
| 소스 | 언어 | 특성 | 용도 |
|------|------|------|------|
| AI-Hub 한국어 음성 코퍼스 | ko | 자유발화/통화체/감정 | 도메인 정합 핵심 |
| 방송/팟캐스트/유튜브 CC | ko/multi | 실환경 잡음·음악 배경 | in-the-wild real |
| LibriSpeech / VCTK / Common Voice | en/multi | 대량, 화자 다양 | 일반화 |
| 음악 보컬(공개) | - | 노래·악기 배경 | 음악/혼합 경로 |

## 2. Fake 생성 계열 (다양성 = unseen 일반화 1순위 변수)
각 real 발화를 여러 생성기로 변환하여 "같은 내용, 다른 생성 아티팩트" 페어 구성.

| 계열 | 도구(예) | 비고 |
|------|----------|------|
| TTS (텍스트→음성) | VITS, XTTS-v2, F5-TTS, CosyVoice, StyleTTS2, 한국어 TTS | 화자 클로닝 포함 |
| VC (음성→음성) | RVC, so-vits-svc, kNN-VC | 보이스피싱 핵심 위협(타인 목소리) |
| 뉴럴 코덱 재합성 | EnCodec, DAC | 압축 아티팩트 자체가 신호 |
| 보코더 재합성 | HiFi-GAN, BigVGAN | mel→wav 재구성 아티팩트 |

> 각 생성기는 **별도 가상환경/도커**로 실행 (의존성 충돌 방지). 산출물은 `data/generated/<generator>/`에 저장하고 메타(생성기, 파라미터, 원본 id)를 `manifest.csv`에 기록.

## 3. 편향 제거 (매우 중요)
모델이 "생성 여부"가 아니라 "채널/화자/길이/언어"를 학습하면 unseen에서 실패.
- real과 fake에 **동일한 후처리 분포** 적용(코덱/잡음/길이 정규화).
- 화자·문장 내용을 real/fake 간 매칭(가능한 경우 동일 원본 기반 변환).
- 언어·샘플레이트·라우드니스 분포를 라벨 간 일치.

## 4. 전화망(Telephony) 증강 — 보이스피싱 도메인 정합
실제 위협은 전화선을 통과. 학습·검증에 반영.
- 8kHz 다운샘플 → **코덱 왕복**(AMR-NB, GSM-FR, G.711 μ-law) → 16kHz 업샘플
- 통화 잡음(회선 잡음, 배경), 클리핑, 밴드패스(300–3400Hz)
- 구현: `src/augment.py`의 `TelephonyCodec`, `Cascade`

## 5. 증강 자원
- RIR: MIT/OpenSLR RIR, room impulse responses → `data/rir_noise/rir/`
- Noise: MUSAN, DEMAND, WHAM! → `data/rir_noise/noise/`
- 음악: MUSDB18 등 반주/악기 → 혼합 경로

## 6. 데이터 분할 (unseen 프로토콜)
- train / val 분할 시 **생성기 단위 leave-one-out**: 특정 생성기 전체를 val로 빼 실제 unseen 추정.
- 언어·코덱 단위 holdout도 병행.
- 최종 보고서엔 "어떤 조건을 unseen으로 두고 검증했는지" 명시 → 신뢰도↑

## 7. 매니페스트 스키마 (`manifest.csv`)
```
path, label, source, generator, orig_id, lang, sr, dur, codec, split, notes
```

## 8. 재현성 / 보고서용 기록
- 각 생성기 버전·설정·프롬프트, 원본 데이터 출처·라이선스, 증강 파라미터 시드 고정
- 통계표(라벨/언어/생성기/코덱별 시간·샘플 수) 자동 생성 스크립트: `scripts/dataset_stats.py` (TODO)
