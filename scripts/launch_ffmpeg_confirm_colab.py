"""Launch real-codec confirmation in the background."""
import os
import subprocess

log = open("/content/ffmpeg_confirm.log", "w")
env = os.environ.copy()
env["HF_HUB_DISABLE_XET"] = "1"
process = subprocess.Popen(
    ["python", "-u", "/content/scripts/colab_eval_ffmpeg_confirm.py"],
    cwd="/content", env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
)
print({"pid": process.pid, "result": "/content/ffmpeg_confirm/result.json"})
