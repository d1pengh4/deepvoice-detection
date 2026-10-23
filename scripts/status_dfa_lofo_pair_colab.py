"""Compact status for the paired DF-Arena/LOFO evaluation."""
import json
import subprocess
from pathlib import Path

path = Path("/content/dfa_lofo_pair/result.json")
if path.exists():
    state = json.loads(path.read_text())
    print({"stage": state.get("stage"), "families": state.get("families"),
           "error": state.get("error")})
workers = subprocess.check_output(["ps", "-eo", "pid=,etime=,args="], text=True)
print([line.strip() for line in workers.splitlines()
       if "/content/scripts/colab_eval_dfa_lofo_pair.py" in line])
