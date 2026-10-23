"""Fit calibration without the held-out TTS family and report transfer metrics."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

from src.calibration import compute_eer


def balanced_append(xs, ys, real, fake):
    n = min(len(real), len(fake))
    xs.extend(real[:n]); ys.extend([0] * n)
    xs.extend(fake[:n]); ys.extend([1] * n)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("scores")
    parser.add_argument("--output")
    parser.add_argument("--fit-domains", default="extcal",
                        help="comma-separated calibration domains; never use unseen")
    args = parser.parse_args()
    data = np.load(args.scores)
    train_scores, train_labels = [], []
    # The unseen_* arrays are never used to fit calibration.
    fit_domains = [x for x in args.fit_domains.split(",") if x]
    if "unseen" in fit_domains:
        raise ValueError("unseen holdout cannot be used for calibration")
    for domain in fit_domains:
        for condition in ("clean", "noise", "phone"):
            balanced_append(train_scores, train_labels,
                            data[f"{domain}_{condition}_real"],
                            data[f"{domain}_{condition}_fake"])
    x = logit(np.clip(np.asarray(train_scores), 1e-6, 1 - 1e-6)).reshape(-1, 1)
    y = np.asarray(train_labels)
    model = LogisticRegression(C=1.0, max_iter=2000).fit(x, y)
    report = {"fit_domains": fit_domains, "heldout_used_for_fit": False,
              "coef": float(model.coef_[0, 0]),
              "intercept": float(model.intercept_[0]), "conditions": {},
              "condition_specific": {}}
    for condition in ("clean", "noise", "phone"):
        real = data[f"unseen_{condition}_real"]
        fake = data[f"unseen_{condition}_fake"]
        raw = np.r_[real, fake]
        labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
        calibrated = model.predict_proba(
            logit(np.clip(raw, 1e-6, 1 - 1e-6)).reshape(-1, 1))[:, 1]
        report["conditions"][condition] = {
            "eer": compute_eer(calibrated, labels),
            "real_fp@0.5": float(np.mean(calibrated[:len(real)] >= .5)),
            "fake_fn@0.5": float(np.mean(calibrated[len(real):] < .5)),
            "log_loss": float(log_loss(labels, calibrated)),
        }
        cond_scores, cond_labels = [], []
        for domain in fit_domains:
            balanced_append(cond_scores, cond_labels,
                            data[f"{domain}_{condition}_real"],
                            data[f"{domain}_{condition}_fake"])
        cond_model = LogisticRegression(C=1.0, max_iter=2000).fit(
            logit(np.clip(np.asarray(cond_scores), 1e-6, 1 - 1e-6)).reshape(-1, 1),
            np.asarray(cond_labels))
        cond_cal = cond_model.predict_proba(
            logit(np.clip(raw, 1e-6, 1 - 1e-6)).reshape(-1, 1))[:, 1]
        cal_real = data[f"{fit_domains[0]}_{condition}_real"]
        cal_real_prob = cond_model.predict_proba(
            logit(np.clip(cal_real, 1e-6, 1 - 1e-6)).reshape(-1, 1))[:, 1]
        operating_points = {}
        for target_fpr in (.01, .02, .05, .10, .15, .20):
            threshold = float(np.quantile(
                cal_real_prob, 1.0 - target_fpr, method="higher"))
            operating_points[f"cal_fpr_{target_fpr:.2f}"] = {
                "threshold": threshold,
                "test_real_fp": float(np.mean(cond_cal[:len(real)] >= threshold)),
                "test_fake_fn": float(np.mean(cond_cal[len(real):] < threshold)),
            }
        report["condition_specific"][condition] = {
            "coef": float(cond_model.coef_[0, 0]),
            "intercept": float(cond_model.intercept_[0]),
            "eer": compute_eer(cond_cal, labels),
            "real_fp@0.5": float(np.mean(cond_cal[:len(real)] >= .5)),
            "fake_fn@0.5": float(np.mean(cond_cal[len(real):] < .5)),
            "log_loss": float(log_loss(labels, cond_cal)),
            "operating_points": operating_points,
        }
    text = json.dumps(report, indent=2)
    print(text)
    if args.output:
        with open(args.output, "w") as handle:
            handle.write(text + "\n")


if __name__ == "__main__":
    main()
