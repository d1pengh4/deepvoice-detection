"""Audio augmentation for deepvoice detection.

Focus areas (competition-specific):
  1. Telephony / codec round-trip  -> match voice-phishing channel (8 kHz, AMR/GSM/G.711)
  2. RIR + noise                   -> in-the-wild robustness
  3. RawBoost-style perturbations  -> generalisation to unseen synthesis artefacts

All ops work on a float32 mono waveform (np.ndarray in [-1, 1]) at a known sample rate.
Compose them with `Cascade`. Ops are randomised per-call so the same clip yields
different augmentations each epoch.

Note: real codec round-trips (AMR/GSM) need ffmpeg. `TelephonyCodec` falls back to a
DSP approximation (band-limit + mu-law quantise) when ffmpeg/codec is unavailable, so
training never hard-fails on a missing binary.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

try:  # optional; only needed if resampling inside ops
    import librosa
except Exception:  # pragma: no cover
    librosa = None


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def _rand(a: float, b: float) -> float:
    return float(np.random.uniform(a, b))


def _resample(wav: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return wav
    if librosa is None:
        raise RuntimeError("librosa required for resampling")
    return librosa.resample(wav, orig_sr=sr_in, target_sr=sr_out)


def _mu_law_quantize(wav: np.ndarray, mu: int = 255) -> np.ndarray:
    """G.711 mu-law style companding round-trip (8-bit)."""
    wav = np.clip(wav, -1.0, 1.0)
    comp = np.sign(wav) * np.log1p(mu * np.abs(wav)) / np.log1p(mu)
    q = np.round((comp + 1) / 2 * mu) / mu * 2 - 1  # 8-bit quantise
    expa = np.sign(q) * (1 / mu) * ((1 + mu) ** np.abs(q) - 1)
    return expa.astype(np.float32)


def _has_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None


# --------------------------------------------------------------------------- #
# base op
# --------------------------------------------------------------------------- #
class Op:
    """Base augmentation op. `p` is the probability of applying it."""

    def __init__(self, p: float = 1.0):
        self.p = p

    def _apply(self, wav: np.ndarray, sr: int) -> np.ndarray:  # override
        raise NotImplementedError

    def __call__(self, wav: np.ndarray, sr: int) -> np.ndarray:
        if np.random.rand() > self.p:
            return wav
        return self._apply(wav.astype(np.float32), sr)


# --------------------------------------------------------------------------- #
# telephony / codec
# --------------------------------------------------------------------------- #
class TelephonyCodec(Op):
    """Simulate a phone-channel round-trip.

    ffmpeg path: encode/decode through a narrowband codec (amr_nb / gsm / g711).
    Fallback:    band-limit to 300-3400 Hz + 8 kHz + mu-law quantise.
    """

    def __init__(self, p: float = 0.5, codecs: Sequence[str] = ("amr_nb", "gsm", "g711")):
        super().__init__(p)
        self.codecs = list(codecs)
        self._ffmpeg = _has_ffmpeg()

    def _apply(self, wav: np.ndarray, sr: int) -> np.ndarray:
        codec = np.random.choice(self.codecs)
        if self._ffmpeg:
            out = self._ffmpeg_roundtrip(wav, sr, codec)
            if out is not None:
                return out
        return self._dsp_fallback(wav, sr)

    def _dsp_fallback(self, wav: np.ndarray, sr: int) -> np.ndarray:
        nb = _resample(wav, sr, 8000)
        # crude band-pass 300-3400 Hz via librosa if available, else just mu-law
        if librosa is not None:
            import scipy.signal as sps

            sos = sps.butter(4, [300, 3400], btype="band", fs=8000, output="sos")
            nb = sps.sosfilt(sos, nb).astype(np.float32)
        nb = _mu_law_quantize(nb)
        return _resample(nb, 8000, sr)

    def _ffmpeg_roundtrip(self, wav: np.ndarray, sr: int, codec: str):
        try:
            import soundfile as sf
        except Exception:
            return None
        # codec -> (ffmpeg codec/format, container ext)
        table = {
            "amr_nb": ("amr_nb", "amr", 8000),
            "gsm": ("libgsm", "gsm", 8000),
            "g711": ("pcm_mulaw", "wav", 8000),
        }
        acodec, ext, csr = table.get(codec, table["g711"])
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "in.wav"
            enc = Path(d) / f"enc.{ext}"
            dec = Path(d) / "out.wav"
            sf.write(src, _resample(wav, sr, csr), csr)
            try:
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(src), "-ar", str(csr), "-ac", "1",
                     "-acodec", acodec, str(enc)],
                    check=True, capture_output=True,
                )
                subprocess.run(
                    ["ffmpeg", "-y", "-i", str(enc), "-ar", str(csr), "-ac", "1", str(dec)],
                    check=True, capture_output=True,
                )
                out, _ = sf.read(dec, dtype="float32")
            except Exception:
                return None
        return _resample(np.asarray(out), csr, sr)


# --------------------------------------------------------------------------- #
# RIR / noise / gain
# --------------------------------------------------------------------------- #
class AddNoise(Op):
    """Mix in a random noise clip at a random SNR from a pool directory."""

    def __init__(self, noise_dir: str | None, snr_db=(5, 20), p: float = 0.5):
        super().__init__(p)
        self.snr_db = snr_db
        self.files = self._scan(noise_dir)

    @staticmethod
    def _scan(d):
        if not d:
            return []
        return [str(p) for p in Path(d).rglob("*") if p.suffix.lower() in {".wav", ".flac", ".mp3"}]

    def _apply(self, wav: np.ndarray, sr: int) -> np.ndarray:
        if not self.files:
            # white noise fallback
            noise = np.random.randn(len(wav)).astype(np.float32)
        else:
            import soundfile as sf

            n, nsr = sf.read(np.random.choice(self.files), dtype="float32")
            if n.ndim > 1:
                n = n.mean(1)
            n = _resample(n, nsr, sr)
            noise = self._tile(n, len(wav))
        snr = _rand(*self.snr_db)
        return self._mix(wav, noise, snr)

    @staticmethod
    def _tile(n, length):
        if len(n) < length:
            n = np.tile(n, int(np.ceil(length / len(n))))
        start = np.random.randint(0, max(1, len(n) - length))
        return n[start:start + length]

    @staticmethod
    def _mix(wav, noise, snr):
        ps = np.mean(wav ** 2) + 1e-9
        pn = np.mean(noise ** 2) + 1e-9
        k = np.sqrt(ps / (pn * (10 ** (snr / 10))))
        return (wav + k * noise).astype(np.float32)


class ApplyRIR(Op):
    """Convolve with a random room impulse response."""

    def __init__(self, rir_dir: str | None, p: float = 0.3):
        super().__init__(p)
        self.files = AddNoise._scan(rir_dir)

    def _apply(self, wav: np.ndarray, sr: int) -> np.ndarray:
        if not self.files:
            return wav
        import soundfile as sf
        import scipy.signal as sps

        rir, rsr = sf.read(np.random.choice(self.files), dtype="float32")
        if rir.ndim > 1:
            rir = rir.mean(1)
        rir = _resample(rir, rsr, sr)
        rir = rir / (np.abs(rir).max() + 1e-9)
        out = sps.fftconvolve(wav, rir)[: len(wav)]
        return out.astype(np.float32)


# --------------------------------------------------------------------------- #
# RawBoost (linear + convolutive + impulsive noise) — simplified
# --------------------------------------------------------------------------- #
class RawBoost(Op):
    """Lightweight RawBoost: random FIR colouring + impulsive noise.

    Reference: Tak et al., "RawBoost" (ICASSP 2022). This is a compact variant
    covering convolutive (random FIR) and impulsive-signal-dependent noise.
    """

    def __init__(self, p: float = 0.5, n_taps=(1, 8), imp_prob=0.001, imp_gain=(0.0, 0.05)):
        super().__init__(p)
        self.n_taps = n_taps
        self.imp_prob = imp_prob
        self.imp_gain = imp_gain

    def _apply(self, wav: np.ndarray, sr: int) -> np.ndarray:
        import scipy.signal as sps

        taps = np.random.randint(*self.n_taps)
        fir = np.random.randn(taps).astype(np.float32)
        fir[0] = 1.0
        out = sps.lfilter(fir, [1.0], wav).astype(np.float32)
        # impulsive noise
        mask = np.random.rand(len(out)) < self.imp_prob
        out[mask] += np.random.randn(mask.sum()).astype(np.float32) * _rand(*self.imp_gain)
        m = np.abs(out).max() + 1e-9
        return (out / m * (np.abs(wav).max() + 1e-9)).astype(np.float32)


# --------------------------------------------------------------------------- #
# spectral / prosody perturbations (voice-compression & rate/pitch mismatch)
# --------------------------------------------------------------------------- #
class LowPassFIR(Op):
    """Random low-pass FIR — simulates lossy voice compression / bandwidth limiting.

    Many phishing channels and streaming codecs roll off high frequencies. Training
    with a random cutoff makes the detector robust to that (and stops it keying on
    high-frequency vocoder artefacts that a codec would have removed anyway).
    """

    def __init__(self, p: float = 0.4, cutoff_hz=(2500, 7000), numtaps: int = 101):
        super().__init__(p)
        self.cutoff_hz = cutoff_hz
        self.numtaps = numtaps

    def _apply(self, wav: np.ndarray, sr: int) -> np.ndarray:
        import scipy.signal as sps

        nyq = sr / 2.0
        cut = min(_rand(*self.cutoff_hz), nyq * 0.98)
        fir = sps.firwin(self.numtaps, cut / nyq)
        return sps.lfilter(fir, [1.0], wav).astype(np.float32)


class PitchShift(Op):
    """Random pitch shift (semitones) via librosa — prosody mismatch augmentation."""

    def __init__(self, p: float = 0.3, semitones=(-2.0, 2.0)):
        super().__init__(p)
        self.semitones = semitones

    def _apply(self, wav: np.ndarray, sr: int) -> np.ndarray:
        if librosa is None:
            return wav
        n = _rand(*self.semitones)
        try:
            return librosa.effects.pitch_shift(wav, sr=sr, n_steps=n).astype(np.float32)
        except Exception:
            return wav


class TimeStretch(Op):
    """Random time-stretch (speed) via librosa, then fit back to the original length.

    Rate != 1 changes tempo; we re-fit to preserve the fixed segment length the
    feature cache expects (crop if longer, edge-pad if shorter).
    """

    def __init__(self, p: float = 0.3, rate=(0.9, 1.1)):
        super().__init__(p)
        self.rate = rate

    def _apply(self, wav: np.ndarray, sr: int) -> np.ndarray:
        if librosa is None:
            return wav
        r = _rand(*self.rate)
        try:
            out = librosa.effects.time_stretch(wav, rate=r).astype(np.float32)
        except Exception:
            return wav
        n = len(wav)
        if len(out) >= n:
            return out[:n]
        return np.pad(out, (0, n - len(out)), mode="edge").astype(np.float32)


# --------------------------------------------------------------------------- #
# cascade
# --------------------------------------------------------------------------- #
@dataclass
class Cascade:
    """Apply a sequence of ops in order. Order matters: codec last mimics the
    real pipeline (record -> room -> noise -> phone channel)."""

    ops: list = field(default_factory=list)

    def __call__(self, wav: np.ndarray, sr: int) -> np.ndarray:
        for op in self.ops:
            wav = op(wav, sr)
        return wav


def default_cascade(sr: int, rir_dir: str | None = None, noise_dir: str | None = None) -> Cascade:
    """The recommended train-time cascade for this competition."""
    return Cascade([
        RawBoost(p=0.4),
        ApplyRIR(rir_dir, p=0.3),
        AddNoise(noise_dir, snr_db=(5, 20), p=0.5),
        TelephonyCodec(p=0.5),  # phone channel last
    ])


@dataclass
class RandomStack:
    """Pick a random `k in [k_min, k_max]` ops from a pool each call and apply in a
    fixed canonical order. Yields *hard*, high-variance augmentation (每 sample 다른
    조합) without exploding into an unrealistic 8-op chain every time.

    Canonical order mimics the physical pipeline (prosody → colour → room → noise →
    band-limit → phone codec), so whichever subset is drawn still composes sensibly.
    """

    pool: list = field(default_factory=list)
    k_min: int = 3
    k_max: int = 5

    def __call__(self, wav: np.ndarray, sr: int) -> np.ndarray:
        k = int(np.random.randint(self.k_min, self.k_max + 1))
        k = min(k, len(self.pool))
        chosen = sorted(np.random.choice(len(self.pool), size=k, replace=False))
        for i in chosen:
            wav = self.pool[i](wav, sr)  # pool ops use p=1.0 → always apply when drawn
        return wav


def hard_cascade(sr: int, rir_dir: str | None = None, noise_dir: str | None = None,
                 k=(3, 5)) -> "RandomStack":
    """Stronger train-time augmentation for the multi-SSL ensemble: each sample gets a
    random 3–5 op stack drawn from prosody/colour/room/noise/band-limit/phone-codec.

    The pool ops keep their own probabilities but RandomStack already guarantees each is
    *selected*, so we set p=1.0 in the pool to make selection deterministic-per-draw.
    Order in `pool` is the canonical physical order (RandomStack applies the drawn
    subset in this order). real/fake symmetry (bias-free contract) is preserved because
    the caller applies the same cascade regardless of label.
    """
    pool = [
        PitchShift(p=1.0),
        TimeStretch(p=1.0),
        RawBoost(p=1.0),
        ApplyRIR(rir_dir, p=1.0),
        AddNoise(noise_dir, snr_db=(5, 20), p=1.0),
        LowPassFIR(p=1.0),
        TelephonyCodec(p=1.0),  # phone channel last
    ]
    return RandomStack(pool=pool, k_min=k[0], k_max=k[1])


if __name__ == "__main__":  # smoke test
    x = np.random.randn(16000).astype(np.float32) * 0.1
    casc = default_cascade(16000)
    y = casc(x, 16000)
    print("default cascade: in", x.shape, "out", y.shape, "ffmpeg", _has_ffmpeg())
    hard = hard_cascade(16000)
    for _ in range(5):
        z = hard(x, 16000)
        assert z.shape == x.shape and np.isfinite(z).all(), z.shape
    print("hard_cascade: 5 random 3-5 op stacks OK, out", z.shape)
