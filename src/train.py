"""Training loop for the 5-output deepvoice detector (Dacon 236749).

    python -m src.train --config configs/base.yaml

Watches the **component-conditional** unseen metric, matching how the server scores:
  FILE-EER (all), VOICE-EER (voice-present only), MUSIC-EER (music-present only),
  VOICE/MUSIC-PRESENT AUC. Aggregated to an estimate of the final score
  0.9*ADS + 0.1*CPS (docs/RESEARCH.md §0), computed on a leave-one-generator-out
  split so the number reflects generalisation, not in-distribution fit.

Offline metric self-test (no data/model/GPU):  python -m src.train --selftest
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

# ADS component weights (within ADS, EER-based) and CPS weights (AUC-based).
ADS_W = {"file": 0.50, "voice": 0.20, "music": 0.30}
CPS_W = {"voice": 0.50, "music": 0.50}


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


# --------------------------------------------------------------------------- #
# metrics
# --------------------------------------------------------------------------- #
def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """EER where `scores` = P(fake), labels 1=fake. Returns nan if a class is absent."""
    from sklearn.metrics import roc_curve
    labels = np.asarray(labels)
    if len(labels) < 2 or labels.min() == labels.max():
        return float("nan")
    fpr, tpr, _ = roc_curve(labels, scores)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return float((fpr[idx] + fnr[idx]) / 2)


def compute_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score
    labels = np.asarray(labels)
    if len(labels) < 2 or labels.min() == labels.max():
        return float("nan")
    return float(roc_auc_score(labels, scores))


def component_metrics(preds: dict, labels: dict, masks: dict) -> dict:
    """preds/labels: arrays for the 5 outputs. masks: bool arrays for voice/music fake.
    Returns the five raw competition components."""
    vfm, mfm = masks["voice_fake"], masks["music_fake"]
    return {
        "FILE_EER": compute_eer(preds["file_fake"], labels["file_fake"]),
        "VOICE_EER": compute_eer(preds["voice_fake"][vfm], labels["voice_fake"][vfm]),
        "MUSIC_EER": compute_eer(preds["music_fake"][mfm], labels["music_fake"][mfm]),
        "VOICE_PRESENT_AUC": compute_auc(preds["voice_present"], labels["voice_present"]),
        "MUSIC_PRESENT_AUC": compute_auc(preds["music_present"], labels["music_present"]),
    }


def summarize(m: dict) -> dict:
    """Aggregate raw components to score estimates. ADS is EER-based; we report it as a
    'higher-is-better' score via (1 - weighted EER). CPS is the AUC mean. final = 0.9*ADS+0.1*CPS.
    (Exact ADS orientation is the organiser's; this tracks relative improvement for selection.)"""
    def g(k):
        v = m[k]
        return 0.0 if v != v else v  # nan-safe
    weer = ADS_W["file"] * g("FILE_EER") + ADS_W["voice"] * g("VOICE_EER") + ADS_W["music"] * g("MUSIC_EER")
    ads = 1.0 - weer
    cps = CPS_W["voice"] * g("VOICE_PRESENT_AUC") + CPS_W["music"] * g("MUSIC_PRESENT_AUC")
    return {"weighted_EER": weer, "ADS": ads, "CPS": cps, "final_est": 0.9 * ads + 0.1 * cps}


@torch.no_grad()
def evaluate(model, loader, device) -> dict:
    model.eval()
    keys = ["file_fake", "voice_fake", "music_fake", "voice_present", "music_present"]
    P = {k: [] for k in keys}
    L = {k: [] for k in keys}
    M = {"voice_fake": [], "music_fake": []}
    for wav, tgt in loader:
        out = model.predict(wav.to(device))
        for k in keys:
            P[k].append(out[k].cpu().numpy())
            L[k].append(tgt[k].numpy())
        M["voice_fake"].append(tgt["voice_fake_mask"].numpy())
        M["music_fake"].append(tgt["music_fake_mask"].numpy())
    P = {k: np.concatenate(v) for k, v in P.items()}
    L = {k: np.concatenate(v) for k, v in L.items()}
    M = {k: np.concatenate(v).astype(bool) for k, v in M.items()}
    metrics = component_metrics(P, L, M)
    metrics.update(summarize(metrics))
    return metrics


# --------------------------------------------------------------------------- #
# training
# --------------------------------------------------------------------------- #
def main(cfg_path: str):
    import yaml
    from torch.utils.data import DataLoader
    from .augment import default_cascade
    from .dataset import DeepvoiceDataset, collate, split_leave_one_generator
    from .model import DeepvoiceMultiTask

    cfg = yaml.safe_load(open(cfg_path))
    device = pick_device()
    print("device:", device, "| config:", cfg_path)

    aug = default_cascade(16000, rir_dir=cfg.get("rir_dir"), noise_dir=cfg.get("noise_dir"))
    train_df, val_df = split_leave_one_generator(cfg["manifest"], cfg["holdout_generator"])
    print(f"train {len(train_df)} | val(unseen '{cfg['holdout_generator']}') {len(val_df)}")

    tr = DeepvoiceDataset(train_df, augment=aug, dur_s=cfg["dur_s"], train=True)
    va = DeepvoiceDataset(val_df, augment=None, dur_s=cfg["dur_s"], train=False)
    trl = DataLoader(tr, batch_size=cfg["batch_size"], shuffle=True,
                     num_workers=cfg["num_workers"], collate_fn=collate, drop_last=True)
    val = DataLoader(va, batch_size=cfg["batch_size"], shuffle=False,
                     num_workers=cfg["num_workers"], collate_fn=collate)

    model = DeepvoiceMultiTask(
        hf_id=cfg["backbone"], dim=cfg["emb_dim"],
        freeze_ssl=cfg["freeze_ssl"], trainable_last_n=cfg["trainable_last_n"],
        music_hf_id=cfg.get("music_backbone"), music_dim=cfg.get("music_emb_dim", 256),
    ).to(device)

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=cfg["epochs"])

    best = -1.0  # maximise final_est
    out_dir = Path(cfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    for ep in range(cfg["epochs"]):
        model.train()
        t0, running = time.time(), 0.0
        for step, (wav, tgt) in enumerate(trl):
            wav = wav.to(device)
            tgt = {k: (v.to(device) if torch.is_tensor(v) else v) for k, v in tgt.items()}
            out = model(wav, tgt)
            loss = out["loss"]
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, cfg["grad_clip"])
            opt.step()
            running += float(loss)
            if step % cfg["log_every"] == 0:
                print(f"ep{ep} step{step} loss {running / (step + 1):.4f}")
        sched.step()

        m = evaluate(model, val, device)
        print(f"== ep{ep} {time.time()-t0:.0f}s | FILE {m['FILE_EER']:.3f} VOICE {m['VOICE_EER']:.3f} "
              f"MUSIC {m['MUSIC_EER']:.3f} | VP-AUC {m['VOICE_PRESENT_AUC']:.3f} MP-AUC {m['MUSIC_PRESENT_AUC']:.3f} "
              f"| final~{m['final_est']:.4f}")
        if m["final_est"] > best:
            best = m["final_est"]
            torch.save({"model": model.state_dict(), "cfg": cfg, "metrics": m}, out_dir / "best.pt")
            print(f"   saved best (final~{best:.4f})")


def _selftest():
    """Offline check of the metric math with synthetic scores (no data/model)."""
    rng = np.random.default_rng(0)
    n = 400
    file_lab = rng.integers(0, 2, n)
    # separable-ish scores: fake gets higher P(fake)
    def sep(lab):
        return np.clip(0.5 * lab + rng.normal(0, 0.2, len(lab)) + 0.25, 0, 1)
    hv = rng.integers(0, 2, n).astype(bool)
    hm = rng.integers(0, 2, n).astype(bool)
    vlab = rng.integers(0, 2, n); mlab = rng.integers(0, 2, n)
    preds = {"file_fake": sep(file_lab), "voice_fake": sep(vlab), "music_fake": sep(mlab),
             "voice_present": np.clip(0.6 * hv + rng.normal(0, 0.2, n) + 0.2, 0, 1),
             "music_present": np.clip(0.6 * hm + rng.normal(0, 0.2, n) + 0.2, 0, 1)}
    labels = {"file_fake": file_lab, "voice_fake": vlab, "music_fake": mlab,
              "voice_present": hv.astype(int), "music_present": hm.astype(int)}
    masks = {"voice_fake": hv, "music_fake": hm}
    m = component_metrics(preds, labels, masks); m.update(summarize(m))
    for k, v in m.items():
        print(f"  {k:20s} {v:.4f}")
    assert 0 <= m["FILE_EER"] <= 0.5 and 0.4 <= m["VOICE_PRESENT_AUC"] <= 1.0
    print("metric self-test OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        _selftest()
    else:
        main(args.config)
