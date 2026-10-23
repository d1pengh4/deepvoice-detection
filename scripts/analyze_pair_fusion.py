"""Select fusion on Kokoro only and report untouched Speechify transfer."""
import argparse
import json

import numpy as np
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve


def eer(real, fake):
    labels = np.r_[np.zeros(len(real)), np.ones(len(fake))]
    scores = np.r_[real, fake]
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    i = int(np.nanargmin(np.abs(fpr - fnr)))
    return float((fpr[i] + fnr[i]) / 2)


def features(dfa, lofo):
    values = np.c_[dfa, lofo]
    return logit(np.clip(values, 1e-6, 1 - 1e-6))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired", required=True)
    parser.add_argument("--kokoro-lofo", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    paired = np.load(args.paired)
    kokoro = np.load(args.kokoro_lofo)
    conditions = ("clean", "noise", "phone")

    train_x, train_y = [], []
    for condition in conditions:
        dr = paired[f"kokoro_{condition}_dfa_real"]
        df = paired[f"kokoro_{condition}_dfa_fake"]
        lr = kokoro[f"unseen_{condition}_real"]
        lf = kokoro[f"unseen_{condition}_fake"]
        if (len(dr), len(df)) != (len(lr), len(lf)):
            raise ValueError(f"paired-order size mismatch for {condition}")
        train_x.append(features(np.r_[dr, df], np.r_[lr, lf]))
        train_y.append(np.r_[np.zeros(len(dr)), np.ones(len(df))])
    train_x, train_y = np.vstack(train_x), np.concatenate(train_y)
    model = LogisticRegression(C=0.1, max_iter=2000, class_weight="balanced")
    model.fit(train_x, train_y)

    report = {
        "selection_family": "kokoro",
        "confirmation_family": "speechify",
        "speechify_used_for_fit": False,
        "coef": model.coef_[0].tolist(),
        "intercept": float(model.intercept_[0]),
        "conditions": {},
    }
    all_dfa_real, all_dfa_fake = [], []
    all_lofo_real, all_lofo_fake = [], []
    all_fused_real, all_fused_fake = [], []
    for condition in conditions:
        dr = paired[f"speechify_{condition}_dfa_real"]
        df = paired[f"speechify_{condition}_dfa_fake"]
        lr = paired[f"speechify_{condition}_lofo_real"]
        lf = paired[f"speechify_{condition}_lofo_fake"]
        probs = model.predict_proba(features(np.r_[dr, df], np.r_[lr, lf]))[:, 1]
        fr, ff = probs[:len(dr)], probs[len(dr):]
        report["conditions"][condition] = {
            "dfa_eer": eer(dr, df), "lofo_eer": eer(lr, lf),
            "fused_eer": eer(fr, ff),
        }
        all_dfa_real.extend(dr); all_dfa_fake.extend(df)
        all_lofo_real.extend(lr); all_lofo_fake.extend(lf)
        all_fused_real.extend(fr); all_fused_fake.extend(ff)
    report["macro_eer"] = {
        key: float(np.mean([v[key] for v in report["conditions"].values()]))
        for key in ("dfa_eer", "lofo_eer", "fused_eer")
    }
    report["pooled_eer"] = {
        "dfa": eer(all_dfa_real, all_dfa_fake),
        "lofo": eer(all_lofo_real, all_lofo_fake),
        "fused": eer(all_fused_real, all_fused_fake),
    }
    text = json.dumps(report, indent=2)
    print(text)
    with open(args.output, "w") as handle:
        handle.write(text + "\n")


if __name__ == "__main__":
    main()
