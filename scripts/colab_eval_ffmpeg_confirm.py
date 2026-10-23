"""Confirmation-only paired evaluation on real ffmpeg GSM and G.711."""
import json
import os
import sys
import traceback
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.colab_eval_dfa_lofo_pair import (
    Detector, dfa_scores, eer, fit, load_eval_audio, lofo_scores,
)
from src.augment import TelephonyCodec

WORK = Path("/content/ffmpeg_confirm")
WORK.mkdir(exist_ok=True)
RES = WORK / "result.json"
STATE = {"stage": "start", "results": {}}


def save():
    tmp = RES.with_suffix(".tmp")
    tmp.write_text(json.dumps(STATE, default=str))
    tmp.replace(RES)


def log(message):
    STATE["stage"] = message
    save()
    print(message, flush=True)


def main():
    log("load Speechify confirmation audio")
    real, fakes = load_eval_audio()
    fake = fakes["speechify"]
    # Keep this real-codec gate bounded while retaining 100 independent examples/class.
    real, fake = real[:100], fake[:100]

    log("load DF-Arena from cache")
    from huggingface_hub import snapshot_download
    from transformers import AutoModel
    dfa_dir = snapshot_download("Speech-Arena-2025/DF_Arena_1B_V_1")
    cwd = os.getcwd()
    os.chdir(dfa_dir)
    try:
        dfa = AutoModel.from_pretrained(
            dfa_dir, trust_remote_code=True, local_files_only=True,
            low_cpu_mem_usage=True).eval().cuda()
    finally:
        os.chdir(cwd)
    fake_index = int(dfa.config.label2id["spoof"])

    log("load Speechify-LOFO")
    lofo = Detector().cuda()
    payload = torch.load("/content/hardgate_v4_lofo/epoch_0.pt",
                         map_location="cpu", weights_only=False)
    lofo.load_state_dict(payload["model"], strict=True)
    lofo.float().eval().cuda()

    arrays = {}
    for codec in ("gsm", "g711"):
        log(f"ffmpeg {codec}")
        op = TelephonyCodec(p=1.0, codecs=(codec,))
        if not op._ffmpeg:
            raise RuntimeError("ffmpeg is unavailable; refusing DSP fallback")
        rw = [fit(op(w, 16000)) for w in real]
        fw = [fit(op(w, 16000)) for w in fake]
        dr, df = dfa_scores(dfa, fake_index, rw), dfa_scores(dfa, fake_index, fw)
        lr, lf = lofo_scores(lofo, rw), lofo_scores(lofo, fw)
        for name, value in (("dfa_real", dr), ("dfa_fake", df),
                            ("lofo_real", lr), ("lofo_fake", lf)):
            arrays[f"{codec}_{name}"] = value
        STATE["results"][codec] = {"dfa_eer": eer(dr, df),
                                    "lofo_eer": eer(lr, lf), "n": len(rw)}
        save()
    np.savez_compressed(WORK / "paired_scores.npz", **arrays)
    STATE["stage"] = "DONE"
    save()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        STATE.update(stage="ERROR", error=str(exc)[:500],
                     traceback=traceback.format_exc()[-3000:])
        save()
        raise
