"""Print compact state for the active LOFO Colab job."""
from pathlib import Path
import json
import subprocess

result = Path("/content/hardgate_v4_lofo/result.json")
log = Path("/content/lofo.log")
if result.exists():
    try:
        state = json.loads(result.read_text())
        print(json.dumps(state, ensure_ascii=False))
    except Exception as exc:
        print("result-read-error", repr(exc))
if log.exists():
    lines = log.read_text(errors="replace").splitlines()
    print("\n".join(lines[-30:]))
print(subprocess.run(
    ["nvidia-smi", "--query-compute-apps=pid,used_memory",
     "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
print(subprocess.run(
    ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used,memory.total",
     "--format=csv,noheader"], capture_output=True, text=True).stdout.strip())
