import json
import subprocess
from pathlib import Path

path = Path("/content/ffmpeg_confirm/result.json")
print(json.loads(path.read_text()) if path.exists() else {"stage": "not-created"})
lines = subprocess.check_output(["ps", "-eo", "pid=,etime=,args="], text=True)
print([x.strip() for x in lines.splitlines()
       if "/content/scripts/colab_eval_ffmpeg_confirm.py" in x])
log = Path("/content/ffmpeg_confirm.log")
if log.exists():
    print(log.read_text()[-3000:])
