"""Minimal polling output for the active LOFO run."""
from pathlib import Path
import json
import subprocess

path = Path("/content/hardgate_v4_lofo/result.json")
if path.exists():
    state = json.loads(path.read_text())
    print({"stage": state.get("stage"), "progress": state.get("progress"),
           "ko_train_synth": state.get("ko_train_synth_progress"),
           "ko_val_synth": state.get("ko_val_synth_progress"),
           "epoch_count": len(state.get("epochs", [])),
           "last_epoch": (state.get("epochs") or [None])[-1],
           "counts": state.get("counts")})
gpu = subprocess.run(
    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
     "--format=csv,noheader"], capture_output=True, text=True)
print("gpu", gpu.stdout.strip())
