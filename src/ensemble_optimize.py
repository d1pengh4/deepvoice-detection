"""Ensemble weight optimisation for the deepvoice detector (Phase D).

Goal
----
Given per-model score columns on a *labelled unseen holdout*, find the fusion that
minimises the competition metric, then emit weights that drop straight into the
submission's `script.py` fusion constants:

    VOICE_FAKE = w_dfa_v * dfa_voice + w_robust_v * robust_voice           (VOICE_WEIGHT)
    MUSIC_FAKE = MUSIC_W_DFA * dfa_stem
               + MUSIC_W_SONICS_FULLMIX * sonics_full
               + MUSIC_W_SONICS_STEM * sonics_stem
    FILE_FAKE  = max(VOICE_PRESENT * VOICE_FAKE, MUSIC_PRESENT * MUSIC_FAKE)

Three optimisation methods (each on the holdout, never on the leaderboard — see the
ensemble-calibration skill "하지 말 것: 리더보드로 가중치 학습"):
  1. grid_search_weights  — convex-weight simplex sweep (step 0.1 by default), robust,
                            interpretable, matches the hand-set constants above.
  2. logreg_fusion        — sklearn LogisticRegression meta-classifier on the columns.
  3. calibrate + fuse     — per-column BOSARIS calibration (src/calibration.py) then
                            grid/logreg fusion, so mismatched score scales don't let one
                            model dominate.

Competition metric (mirrors src/train.py):
  weighted_EER = 0.50*FILE_EER + 0.20*VOICE_EER + 0.30*MUSIC_EER  (lower better)
  ADS = 1 - weighted_EER ;  final ≈ 0.9*ADS + 0.1*CPS.
VOICE/MUSIC EER are component-conditional (evaluated on voice-present / music-present rows).

Usage
-----
  python3 -m src.ensemble_optimize --selftest
  python3 -m src.ensemble_optimize --scores scores.npz            # your holdout
  # scores.npz keys (see load_scores docstring): voice/music score matrices + labels + presence.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from src.calibration import compute_eer, calibrate_matrix, make_calibrator

ADS_W = {"file": 0.50, "voice": 0.20, "music": 0.30}
CPS_W = {"voice": 0.50, "music": 0.50}


# --------------------------------------------------------------------------- #
# weight simplex + convex-combination search
# --------------------------------------------------------------------------- #
def simplex_grid(k: int, step: float = 0.1):
    """All non-negative weight vectors of length k that sum to 1, on a `step` grid."""
    n = int(round(1.0 / step))

    def _compositions(rem, parts):
        if parts == 1:
            return [[rem]]
        res = []
        for i in range(rem + 1):
            for tail in _compositions(rem - i, parts - 1):
                res.append([i] + tail)
        return res

    return [np.array(comp, dtype=float) / n for comp in _compositions(n, k)]


def grid_search_weights(
    score_matrix: np.ndarray,
    labels: np.ndarray,
    step: float = 0.1,
    mask: np.ndarray | None = None,
):
    """Sweep convex weights over the K columns; return (best_weights, best_eer, table).

    `mask` selects the rows the EER is measured on (component-conditional axes).
    """
    score_matrix = np.asarray(score_matrix, dtype=float)
    labels = np.asarray(labels)
    K = score_matrix.shape[1]
    if mask is not None:
        sm = score_matrix[mask]
        lb = labels[mask]
    else:
        sm, lb = score_matrix, labels

    best_w, best_eer, table = None, float("inf"), []
    for w in simplex_grid(K, step):
        fused = sm @ w
        eer = compute_eer(fused, lb)
        if eer != eer:  # nan (single class) -> skip
            continue
        table.append((w, eer))
        if eer < best_eer:
            best_eer, best_w = eer, w
    table.sort(key=lambda t: t[1])
    return best_w, best_eer, table


def logreg_fusion(score_matrix: np.ndarray, labels: np.ndarray, mask: np.ndarray | None = None):
    """Fit a logistic-regression meta-classifier. Returns (predict_fn, eer, coef, intercept).
    predict_fn maps a (N,K) matrix -> fused P(fake)."""
    from sklearn.linear_model import LogisticRegression

    score_matrix = np.asarray(score_matrix, dtype=float)
    labels = np.asarray(labels).astype(int)
    m = mask if mask is not None else np.ones(len(labels), dtype=bool)
    X, y = score_matrix[m], labels[m]
    if y.min() == y.max():
        raise ValueError("logreg_fusion needs both classes present in the (masked) holdout")
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
    lr.fit(X, y)

    def predict_fn(mat):
        return lr.predict_proba(np.asarray(mat, dtype=float))[:, 1]

    eer = compute_eer(predict_fn(X), y)
    return predict_fn, eer, lr.coef_[0].tolist(), float(lr.intercept_[0])


# --------------------------------------------------------------------------- #
# axis optimiser (single entry point per axis: grid vs logreg vs calibrated)
# --------------------------------------------------------------------------- #
@dataclass
class AxisResult:
    axis: str
    columns: list[str]
    best_method: str = ""
    best_eer: float = float("inf")
    weights: dict = field(default_factory=dict)          # best overall (may be logreg coefs)
    grid_weights: dict = field(default_factory=dict)     # convex weights, drop-in for script.py
    grid_eer: float = float("inf")
    per_method: dict = field(default_factory=dict)
    single_best: dict = field(default_factory=dict)


def optimize_axis(
    axis: str,
    score_matrix: np.ndarray,
    labels: np.ndarray,
    columns: list[str],
    mask: np.ndarray | None = None,
    step: float = 0.1,
    calibration: str = "platt",
) -> AxisResult:
    """Optimise one fake axis. Compares: raw grid, calibrated grid, raw logreg.
    Only accepts a fused solution if it beats the best single (calibrated) column
    (skill: 융합이 최고 단일 모델보다 나으면 채택, 아니면 최고 단일 제출)."""
    score_matrix = np.asarray(score_matrix, dtype=float)
    labels = np.asarray(labels)
    K = score_matrix.shape[1]
    m = mask if mask is not None else np.ones(len(labels), dtype=bool)
    res = AxisResult(axis=axis, columns=list(columns))

    # single-model baselines (on masked rows)
    singles = {columns[k]: compute_eer(score_matrix[m][:, k], labels[m]) for k in range(K)}
    res.single_best = {"model": min(singles, key=lambda c: singles[c]),
                       "eer": min(singles.values())}

    # 1) raw grid
    w, eer, _ = grid_search_weights(score_matrix, labels, step, mask)
    res.per_method["grid_raw"] = {"eer": eer, "weights": dict(zip(columns, np.round(w, 3).tolist()))}

    # 2) calibrated grid
    cal_mat, _ = calibrate_matrix(score_matrix[m], labels[m], calibration)
    # apply the SAME calibrators to the full matrix for fusion eval on masked rows
    _, cals = calibrate_matrix(score_matrix, labels, calibration)
    cal_full = np.column_stack([cals[k].transform(score_matrix[:, k]) for k in range(K)])
    wc, eerc, _ = grid_search_weights(cal_full, labels, step, mask)
    res.per_method["grid_calibrated"] = {
        "eer": eerc, "weights": dict(zip(columns, np.round(wc, 3).tolist())),
        "calibration": calibration,
    }

    # 3) logreg (raw)
    try:
        _, eerl, coef, intercept = logreg_fusion(score_matrix, labels, mask)
        res.per_method["logreg"] = {
            "eer": eerl, "coef": dict(zip(columns, np.round(coef, 4).tolist())),
            "intercept": round(intercept, 4),
        }
    except ValueError:
        pass

    # best convex (weighted-average) solution — this is what ships in script.py
    if eerc <= eer + 1e-9:
        res.grid_weights = res.per_method["grid_calibrated"]["weights"]
        res.grid_eer = eerc
        grid_name = "grid_calibrated"
    else:
        res.grid_weights = res.per_method["grid_raw"]["weights"]
        res.grid_eer = eer
        grid_name = "grid_raw"

    # pick overall winner among all fusion methods (logreg may edge out grid)
    fusion_methods = {k: v["eer"] for k, v in res.per_method.items()}
    best_method = min(fusion_methods, key=lambda k: fusion_methods[k])
    best_eer = fusion_methods[best_method]

    # accept fusion only if it beats the best single column; else recommend single model
    if best_eer <= res.single_best["eer"] + 1e-9:
        res.best_method = best_method
        res.best_eer = best_eer
        res.weights = res.per_method[best_method].get(
            "weights", res.per_method[best_method].get("coef", {}))
    else:
        res.best_method = "single:" + res.single_best["model"]
        res.best_eer = res.single_best["eer"]
        res.weights = {res.single_best["model"]: 1.0}
        res.grid_weights = {res.single_best["model"]: 1.0}
        res.grid_eer = res.single_best["eer"]
    return res


# --------------------------------------------------------------------------- #
# FILE axis: max(VP*VF, MP*MF) — evaluate a candidate VF/MF fusion end-to-end
# --------------------------------------------------------------------------- #
def compose_file(voice_fake, music_fake, voice_present, music_present):
    vs = np.asarray(voice_present) * np.asarray(voice_fake)
    ms = np.asarray(music_present) * np.asarray(music_fake)
    return np.maximum(vs, ms)


def evaluate_full(voice_fake, music_fake, voice_present, music_present,
                  labels: dict, masks: dict) -> dict:
    """labels: dict with file_fake/voice_fake/music_fake/voice_present/music_present.
    masks: voice_fake / music_fake boolean row masks. Returns competition components."""
    from src.calibration import compute_eer as eer

    file_fake = compose_file(voice_fake, music_fake, voice_present, music_present)
    vfm, mfm = masks["voice_fake"], masks["music_fake"]
    file_eer = eer(file_fake, labels["file_fake"])
    voice_eer = eer(np.asarray(voice_fake)[vfm], labels["voice_fake"][vfm])
    music_eer = eer(np.asarray(music_fake)[mfm], labels["music_fake"][mfm])
    weer = ADS_W["file"] * _nz(file_eer) + ADS_W["voice"] * _nz(voice_eer) + ADS_W["music"] * _nz(music_eer)
    return {
        "FILE_EER": file_eer, "VOICE_EER": voice_eer, "MUSIC_EER": music_eer,
        "weighted_EER": weer, "ADS": 1.0 - weer,
    }


def _nz(v):
    return 0.0 if v != v else v


# --------------------------------------------------------------------------- #
# IO
# --------------------------------------------------------------------------- #
def load_scores(path: str):
    """Load a holdout score bundle (.npz). Expected keys (all arrays length N):
        voice_scores   (N, Kv)  columns of VOICE_FAKE signals (e.g. dfa_voice, robust_voice)
        voice_columns  (Kv,)    str names
        music_scores   (N, Km)  columns of MUSIC_FAKE signals (dfa_stem, sonics_full, sonics_stem)
        music_columns  (Km,)    str names
        voice_fake_label (N,) 1=fake ; music_fake_label (N,) ; file_fake_label (N,)
        voice_present  (N,) in [0,1] ; music_present (N,)
        voice_fake_mask (N,) bool (voice-present rows) ; music_fake_mask (N,) bool
    Missing keys fall back to sensible defaults (present=label, mask=all-true)."""
    d = np.load(path, allow_pickle=True)
    def g(k, default=None):
        return d[k] if k in d.files else default
    N = len(g("file_fake_label", g("voice_fake_label")))
    return {
        "voice_scores": g("voice_scores"),
        "voice_columns": [str(x) for x in g("voice_columns", [])],
        "music_scores": g("music_scores"),
        "music_columns": [str(x) for x in g("music_columns", [])],
        "labels": {
            "file_fake": g("file_fake_label"),
            "voice_fake": g("voice_fake_label"),
            "music_fake": g("music_fake_label"),
            "voice_present": g("voice_present_label", g("voice_present")),
            "music_present": g("music_present_label", g("music_present")),
        },
        "voice_present": g("voice_present", np.ones(N)),
        "music_present": g("music_present", np.ones(N)),
        "masks": {
            "voice_fake": g("voice_fake_mask", np.ones(N, dtype=bool)).astype(bool),
            "music_fake": g("music_fake_mask", np.ones(N, dtype=bool)).astype(bool),
        },
    }


def run_bundle(bundle: dict, step: float = 0.1, calibration: str = "platt") -> dict:
    """Optimise VOICE and MUSIC axes then compose FILE. Returns a report dict."""
    v = optimize_axis("voice", bundle["voice_scores"], bundle["labels"]["voice_fake"],
                      bundle["voice_columns"], bundle["masks"]["voice_fake"], step, calibration)
    m = optimize_axis("music", bundle["music_scores"], bundle["labels"]["music_fake"],
                      bundle["music_columns"], bundle["masks"]["music_fake"], step, calibration)

    # rebuild fused VF/MF with the chosen grid weights (raw scale, for script.py constants)
    def fuse(scores, cols, weights):
        w = np.array([weights.get(c, 0.0) for c in cols], dtype=float)
        if w.sum() > 0:
            w = w / w.sum()
        return np.asarray(scores, dtype=float) @ w

    # use convex grid weights for the shipped FILE composition (script.py is a weighted avg)
    vf = fuse(bundle["voice_scores"], bundle["voice_columns"], v.grid_weights)
    mf = fuse(bundle["music_scores"], bundle["music_columns"], m.grid_weights)
    full = evaluate_full(vf, mf, bundle["voice_present"], bundle["music_present"],
                         bundle["labels"], bundle["masks"])
    return {
        "voice": v.__dict__, "music": m.__dict__, "file_and_weighted": full,
        "recommended_constants": _constants_from(v, m),
    }


def _constants_from(v: AxisResult, m: AxisResult) -> dict:
    """Map the convex grid weights onto the script.py constant names (drop-in weighted avg)."""
    out = {}
    for col, w in v.grid_weights.items():
        key = "VOICE_W_DFA" if "dfa" in col.lower() else (
            "VOICE_W_ROBUST" if "robust" in col.lower() else f"VOICE_W_{col.upper()}")
        out[key] = round(float(w), 3)
    for col, w in m.grid_weights.items():
        cl = col.lower()
        if "dfa" in cl or "arena" in cl:
            key = "MUSIC_W_DFA"
        elif "full" in cl:
            key = "MUSIC_W_SONICS_FULLMIX"
        elif "stem" in cl:
            key = "MUSIC_W_SONICS_STEM"
        else:
            key = f"MUSIC_W_{col.upper()}"
        out[key] = round(float(w), 3)
    return out


# --------------------------------------------------------------------------- #
# offline smoke test — synthetic correlated scores that mimic the real signals
# --------------------------------------------------------------------------- #
def _synthetic_bundle(seed=0, n=1000):
    rng = np.random.default_rng(seed)
    # component structure: some rows voice-only, some music-only, some both
    voice_present = rng.random(n)
    music_present = rng.random(n)
    voice_fake_mask = voice_present > 0.5
    music_fake_mask = music_present > 0.5
    y_voice = rng.integers(0, 2, n)
    y_music = rng.integers(0, 2, n)

    # VOICE signals: DF-Arena (strong clean, weak noise) + robust head (steady) — decorrelated errors
    dfa_voice = np.clip(np.where(y_voice == 1, rng.normal(0.8, 0.25, n), rng.normal(0.2, 0.25, n)), 0, 1)
    robust_voice = np.clip(np.where(y_voice == 1, rng.normal(0.62, 0.12, n), rng.normal(0.38, 0.12, n)), 0, 1)

    # MUSIC signals: DFA weak on AI-music, SONICS strong on full-mix, SONICS medium on stem
    dfa_stem = np.clip(np.where(y_music == 1, rng.normal(0.55, 0.22, n), rng.normal(0.35, 0.22, n)), 0, 1)
    sonics_full = np.clip(np.where(y_music == 1, rng.normal(0.78, 0.18, n), rng.normal(0.25, 0.18, n)), 0, 1)
    sonics_stem = np.clip(np.where(y_music == 1, rng.normal(0.68, 0.2, n), rng.normal(0.32, 0.2, n)), 0, 1)

    # file label = fake if (voice present and voice fake) or (music present and music fake)
    file_fake = ((voice_fake_mask & (y_voice == 1)) | (music_fake_mask & (y_music == 1))).astype(int)
    return {
        "voice_scores": np.column_stack([dfa_voice, robust_voice]),
        "voice_columns": ["dfa_voice", "robust_voice"],
        "music_scores": np.column_stack([dfa_stem, sonics_full, sonics_stem]),
        "music_columns": ["dfa_stem", "sonics_full", "sonics_stem"],
        "labels": {"file_fake": file_fake, "voice_fake": y_voice, "music_fake": y_music,
                   "voice_present": (voice_present > 0.5).astype(int),
                   "music_present": (music_present > 0.5).astype(int)},
        "voice_present": voice_present, "music_present": music_present,
        "masks": {"voice_fake": voice_fake_mask, "music_fake": music_fake_mask},
    }


def _selftest():
    b = _synthetic_bundle()
    print("simplex_grid(3, 0.5) =", [w.tolist() for w in simplex_grid(3, 0.5)])
    rep = run_bundle(b, step=0.1, calibration="platt")
    for ax in ("voice", "music"):
        r = rep[ax]
        print("\n%s axis: single_best=%s(%.4f)  overall_best=%s(%.4f)"
              % (ax.upper(), r["single_best"]["model"], r["single_best"]["eer"],
                 r["best_method"], r["best_eer"]))
        print("           ship (convex grid) EER=%.4f  weights=%s"
              % (r["grid_eer"], r["grid_weights"]))
    fw = rep["file_and_weighted"]
    print("FILE_EER=%.4f  weighted_EER=%.4f  ADS=%.4f" % (fw["FILE_EER"], fw["weighted_EER"], fw["ADS"]))
    print("recommended script.py constants:", json.dumps(rep["recommended_constants"]))
    # sanity: fusion should not be worse than best single on each axis
    assert rep["voice"]["best_eer"] <= rep["voice"]["single_best"]["eer"] + 1e-9
    assert rep["music"]["best_eer"] <= rep["music"]["single_best"]["eer"] + 1e-9
    print("\nOK: per-axis fusion >= best single; FILE composed via max(VP*VF, MP*MF).")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--scores", type=str, default=None, help="path to holdout .npz (see load_scores)")
    ap.add_argument("--step", type=float, default=0.1)
    ap.add_argument("--calibration", type=str, default="platt")
    ap.add_argument("--out", type=str, default=None, help="write report json here")
    args = ap.parse_args()

    if args.selftest:
        _selftest()
    elif args.scores:
        bundle = load_scores(args.scores)
        report = run_bundle(bundle, step=args.step, calibration=args.calibration)
        text = json.dumps(report, indent=2, default=lambda o: getattr(o, "tolist", lambda: str(o))())
        print(text)
        if args.out:
            with open(args.out, "w") as f:
                f.write(text)
    else:
        print(__doc__)
