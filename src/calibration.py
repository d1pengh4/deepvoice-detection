"""BOSARIS-style score calibration for the deepvoice ensemble.

Why this exists
---------------
The three MUSIC_FAKE signals (DF-Arena on stems, SONICS on full-mix, SONICS on
stems) and the VOICE_FAKE signals (DF-Arena, robust XLS-R+WavLM head) all live in
[0,1], but their *distributions* differ: DF-Arena is bimodal and confident on clean
audio, SONICS is softer, the robust head is BCE-sigmoid. Averaging raw scores lets
whichever model has the widest spread dominate the fused score. The ensemble skill
mandates: **calibrate first, then fuse, then threshold** (all on the unseen holdout).

A calibrator learns a monotone map score -> calibrated score (a probability or a
log-likelihood ratio) on a labelled holdout, then applies it to the test scores. It
is monotone, so it never changes a *single* model's EER — its whole job is to put
different models on a common scale so the *fused* EER improves.

Provided calibrators (all: `.fit(scores, labels).transform(scores)`):
  - MinMaxCalibrator  : rank-preserving [0,1] rescale (fit min/max on holdout).
  - ZScoreCalibrator  : standardise then sigmoid (distribution-aware, robust to outliers via clip).
  - PlattCalibrator   : 1-D logistic regression (BOSARIS linear calibration -> posterior).
  - IsotonicCalibrator: non-parametric monotone fit (best when enough holdout data).
  - GaussianLLRCalibrator: fit per-class Gaussians -> log-likelihood ratio (classic BOSARIS).

labels: 1 = fake (positive / spoof), 0 = real (bonafide).  scores: P(fake), higher = more fake.

Run `python3 -m src.calibration --selftest` for an offline smoke test.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-7


# --------------------------------------------------------------------------- #
# metric (kept identical to src/train.py:compute_eer so numbers are comparable)
# --------------------------------------------------------------------------- #
def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """EER where `scores` = P(fake), labels 1=fake. nan if a class is absent."""
    from sklearn.metrics import roc_curve

    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels)
    if len(labels) < 2 or labels.min() == labels.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30, 30)))


# --------------------------------------------------------------------------- #
# calibrators
# --------------------------------------------------------------------------- #
class BaseCalibrator:
    name = "base"

    def fit(self, scores: np.ndarray, labels: np.ndarray) -> "BaseCalibrator":
        raise NotImplementedError

    def transform(self, scores: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def fit_transform(self, scores, labels):
        return self.fit(scores, labels).transform(scores)


class MinMaxCalibrator(BaseCalibrator):
    """Rank-preserving rescale to [0,1] using holdout min/max (robust percentile option)."""

    name = "minmax"

    def __init__(self, p_low: float = 1.0, p_high: float = 99.0):
        self.p_low, self.p_high = p_low, p_high
        self.lo = 0.0
        self.hi = 1.0

    def fit(self, scores, labels=None):
        s = np.asarray(scores, dtype=float)
        self.lo = float(np.percentile(s, self.p_low))
        self.hi = float(np.percentile(s, self.p_high))
        if self.hi - self.lo < EPS:
            self.hi = self.lo + 1.0
        return self

    def transform(self, scores):
        s = np.asarray(scores, dtype=float)
        return np.clip((s - self.lo) / (self.hi - self.lo), 0.0, 1.0)


class ZScoreCalibrator(BaseCalibrator):
    """Standardise on holdout stats, squash with sigmoid. Distribution-aware, cheap."""

    name = "zscore"

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self.mu = 0.0
        self.sd = 1.0

    def fit(self, scores, labels=None):
        s = np.asarray(scores, dtype=float)
        self.mu = float(np.mean(s))
        self.sd = float(np.std(s) + EPS)
        return self

    def transform(self, scores):
        s = np.asarray(scores, dtype=float)
        return _sigmoid(self.scale * (s - self.mu) / self.sd)


class PlattCalibrator(BaseCalibrator):
    """1-D logistic regression: p_fake = sigmoid(a*score + b). BOSARIS linear calibration.
    Returns a well-behaved posterior probability. Needs both classes in the holdout."""

    name = "platt"

    def __init__(self):
        self.a = 1.0
        self.b = 0.0

    def fit(self, scores, labels):
        from sklearn.linear_model import LogisticRegression

        s = np.asarray(scores, dtype=float).reshape(-1, 1)
        y = np.asarray(labels).astype(int)
        if y.min() == y.max():  # degenerate holdout -> identity
            self.a, self.b = 1.0, 0.0
            return self
        lr = LogisticRegression(C=1e6, solver="lbfgs")
        lr.fit(s, y)
        self.a = float(lr.coef_[0, 0])
        self.b = float(lr.intercept_[0])
        return self

    def transform(self, scores):
        s = np.asarray(scores, dtype=float)
        return _sigmoid(self.a * s + self.b)


class IsotonicCalibrator(BaseCalibrator):
    """Non-parametric monotone map. Most flexible; wants a reasonably sized holdout."""

    name = "isotonic"

    def __init__(self):
        self.ir = None

    def fit(self, scores, labels):
        from sklearn.isotonic import IsotonicRegression

        s = np.asarray(scores, dtype=float)
        y = np.asarray(labels).astype(float)
        self.ir = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
        self.ir.fit(s, y)
        return self

    def transform(self, scores):
        if self.ir is None:
            return np.asarray(scores, dtype=float)
        return self.ir.predict(np.asarray(scores, dtype=float))


class GaussianLLRCalibrator(BaseCalibrator):
    """Classic BOSARIS: fit N(mu,sd) per class, output log-likelihood ratio -> sigmoid posterior.
    Turns arbitrary score scales into a common LLR scale suitable for fusion/thresholding."""

    name = "gaussian_llr"

    def __init__(self, as_probability: bool = True):
        self.as_probability = as_probability
        self.m1 = self.m0 = 0.0
        self.s1 = self.s0 = 1.0

    def fit(self, scores, labels):
        s = np.asarray(scores, dtype=float)
        y = np.asarray(labels).astype(int)
        pos, neg = s[y == 1], s[y == 0]
        if len(pos) < 2 or len(neg) < 2:
            self.m1 = self.m0 = float(np.mean(s))
            self.s1 = self.s0 = float(np.std(s) + EPS)
            return self
        self.m1, self.s1 = float(np.mean(pos)), float(np.std(pos) + EPS)
        self.m0, self.s0 = float(np.mean(neg)), float(np.std(neg) + EPS)
        return self

    def _llr(self, s):
        lp = -np.log(self.s1) - 0.5 * ((s - self.m1) / self.s1) ** 2
        ln = -np.log(self.s0) - 0.5 * ((s - self.m0) / self.s0) ** 2
        return lp - ln

    def transform(self, scores):
        s = np.asarray(scores, dtype=float)
        llr = self._llr(s)
        return _sigmoid(llr) if self.as_probability else llr


CALIBRATORS = {
    c.name: c
    for c in (
        MinMaxCalibrator,
        ZScoreCalibrator,
        PlattCalibrator,
        IsotonicCalibrator,
        GaussianLLRCalibrator,
    )
}


def make_calibrator(name: str) -> BaseCalibrator:
    if name not in CALIBRATORS:
        raise KeyError(f"unknown calibrator {name!r}; have {sorted(CALIBRATORS)}")
    return CALIBRATORS[name]()


def calibrate_matrix(score_matrix: np.ndarray, labels: np.ndarray, method: str = "platt"):
    """Fit one calibrator per column on the holdout, return (calibrated_matrix, calibrators).

    score_matrix: (N, K) with K model score columns. labels: (N,) 1=fake.
    Fit + transform are on the same holdout here; for a true test set, call
    `.transform` of each returned calibrator on the test columns.
    """
    score_matrix = np.asarray(score_matrix, dtype=float)
    N, K = score_matrix.shape
    out = np.zeros_like(score_matrix)
    cals = []
    for k in range(K):
        cal = make_calibrator(method).fit(score_matrix[:, k], labels)
        out[:, k] = cal.transform(score_matrix[:, k])
        cals.append(cal)
    return out, cals


# --------------------------------------------------------------------------- #
# offline smoke test
# --------------------------------------------------------------------------- #
def _selftest():
    rng = np.random.default_rng(0)
    n = 800
    y = np.concatenate([np.ones(n // 2), np.zeros(n // 2)])
    # model A: well separated but on a compressed [0.4,0.6] scale
    a = np.where(y == 1, rng.normal(0.58, 0.03, n), rng.normal(0.42, 0.03, n))
    # model B: same discriminability but on a wide [0,1] scale with an offset
    b = np.where(y == 1, rng.normal(0.7, 0.15, n), rng.normal(0.3, 0.15, n))
    a = np.clip(a, 0, 1)
    b = np.clip(b, 0, 1)

    print("single-model EER:  A=%.4f  B=%.4f" % (compute_eer(a, y), compute_eer(b, y)))
    raw_avg = compute_eer(0.5 * a + 0.5 * b, y)
    print("raw 50/50 average EER: %.4f  (B's wide scale dominates)" % raw_avg)

    for method in ["minmax", "zscore", "platt", "isotonic", "gaussian_llr"]:
        cal_a = make_calibrator(method).fit_transform(a, y)
        cal_b = make_calibrator(method).fit_transform(b, y)
        # monotone => single-model EER unchanged (sanity)
        assert abs(compute_eer(cal_a, y) - compute_eer(a, y)) < 1e-9, method
        fused = compute_eer(0.5 * cal_a + 0.5 * cal_b, y)
        print("  calibrate[%-12s] then fuse EER: %.4f" % (method, fused))

    print("OK: calibration is monotone (single EER preserved); "
          "calibrated fusion recovers the compressed model's signal.")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
    else:
        print(__doc__)
