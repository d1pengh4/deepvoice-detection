# Deep Voice Detection — Audio Deepfake Detection for Voice-Phishing Defense

Our entry to the DACON competition **"AI Detection Model for Countering Deep-Voice Crime"** (#236749), hosted by the National Forensic Service (Korea) and run by DACON.

- **Task:** detect AI-generated or AI-manipulated audio (speech, music, and mixtures) in realistic phone-call conditions.
- **Constraints:** no training data was provided, so we built our own. Evaluation uses **unseen generators**. Inference runs offline as a code submission (L4 22 GB GPU, 60-minute limit).
- **Timeline:** data released 2026-08-26, submissions closed 2026-09-29.

## Problem

For each clip (4 s – 1 min, 16 kHz, MP3/WAV/FLAC, including telephone-channel audio), the model predicts five probabilities:

| Output | Meaning |
|---|---|
| `FILE_FAKE` | the file as a whole contains generated content |
| `VOICE_FAKE` | the voice track is generated |
| `MUSIC_FAKE` | the music track is generated |
| `VOICE_PRESENT` / `MUSIC_PRESENT` | voice or music is present |

**Score** = 0.9 × ADS + 0.1 × CPS
- **ADS** is EER-based. It weights FILE 50%, VOICE 20%, and MUSIC 30%.
- **CPS** is the AUC for voice and music presence.

## Approach

### Baseline
We started from the official pipeline:
1. **PANNs** detect presence.
2. **HTDemucs** separates vocals from music.
3. **DF-Arena-1B** (XLS-R-1B + Conformer) judges spoofing.

The baseline scored **0.6909**.

### Diagnostics
We stress-tested DF-Arena on synthetic data with simulated degradations:
- **Clean audio:** EER was 0.0 for every generator we tried, including VITS, SpeechT5, Bark, and XTTS.
- **Codecs** (narrowband, μ-law, MP3): EER stayed at 0.0.
- **Noise and phone channels:** EER rose to 0.22 with noise at SNR 10 dB and 0.14 with phone-channel effects.

We concluded that real-world degradation and music are the main sources of error.

### Music axis (the gains came from here)
- **SONICS** (SpecTTTra, ICLR 2025) detects AI-generated music. We fused it with DF-Arena:
  `MUSIC_FAKE = 0.25·DFA(stem) + 0.45·SONICS(full mix) + 0.30·SONICS(stem)`. This added **+0.010**.
- We changed segment aggregation from `max` to **top-k mean**, which reduces false positives. This added **+0.003** with no training.
- **L-series:** we trained a **MERT-v1-330M** music-stem head on a self-built music corpus. The corpus mixed MusicGen, Stable Audio, AudioLDM 1/2, Suno, Udio, EnCodec/DAC resynthesis, and real music. We applied degradation augmentation and averaged a 3-seed ensemble. This brought the score to **0.7575**.

### Voice axis (negative results)
Every attempt to fuse a self-trained voice model with DF-Arena made the leaderboard score worse:

| Attempt | Δ vs. best |
|---|---|
| Frozen SSL + pooling head | −0.020 |
| XLS-R-300M + AASIST, full fine-tuning on ASVspoof 2019 LA | −0.071 |
| Leave-one-family-out fused model | −0.058 |
| Full-mix FILE evidence | −0.0008 |

These models reached near-zero EER on our offline degraded and unseen holdouts. Even so, the gains did not transfer. The main failure was **false positives on unseen real (Korean) speech**. We kept DF-Arena for the voice and file axes.

## Results (public leaderboard)

| Version | Change | Score | ADS | CPS |
|---|---|---|---|---|
| baseline | official pipeline | 0.6909 | 0.6578 | 0.9893 |
| v3 | + SONICS music ensemble | 0.7004 | 0.6683 | 0.9893 |
| agg_v4 | + top-k mean aggregation | 0.7035 | 0.6717 | 0.9893 |
| L4 | + MERT music-stem head | 0.7553 | 0.7293 | 0.9893 |
| **L5** | **L4 data, 3-seed ensemble** | **0.7575** | **0.7317** | 0.9893 |
| L7 / L8 | larger data recipe | 0.7530 / 0.7522 | 0.7267 / 0.7259 | 0.9893 |

The full history is in [`submissions/VERSIONS.md`](submissions/VERSIONS.md).

## Repository layout

```
configs/        experiment configs (yaml)
src/
  augment.py    telephony/codec/RawBoost/RIR/noise cascade augmentation
  separation.py vocal source-separation hook (Demucs)
  model*.py     SSL front-ends (XLS-R / WavLM / MERT) + AASIST / multitask heads
  features*.py  layer-wise mean⊕std pooled SSL features
  fusion_v2.py, calibration.py, ensemble_optimize.py  score fusion & calibration
  dataset.py, train.py, infer.py
scripts/        Colab data-generation, training, evaluation and submission-build scripts
submit/         final offline inference script (script.py)
tests/          unit tests
docs/           strategy, data plan, data/model reports (Korean)
output/         example submission CSVs
```

Model weights, generated datasets, and submission bundles are **not included** because of their size and licensing.

## Setup

```bash
pip install -r requirements.txt
```

Most training and data-generation scripts (`scripts/colab_*.py`) were written for Google Colab with an L4 GPU.

## Key lessons
- On clean audio, EER is near zero for everything. Validate only on **degraded, unseen-generator holdouts**, and even those may not predict leaderboard transfer.
- A stronger self-trained voice model can **hurt** after fusion when it is miscalibrated on out-of-domain real speech.
- Changing **one thing per submission** made it possible to attribute every score change.
