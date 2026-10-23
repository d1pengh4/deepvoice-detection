"""Launch the paired complementarity evaluation without blocking the notebook."""
import os
import subprocess

env = os.environ.copy()
env.update({
    "HF_HUB_DISABLE_XET": "1",
    "KOKORO_CKPT": "/content/checkpoint-not-uploaded.pt",
    "SPEECHIFY_CKPT": "/content/hardgate_v4_lofo/epoch_0.pt",
})
log = open("/content/dfa_lofo_pair.log", "w")
process = subprocess.Popen(
    ["python", "-u", "/content/scripts/colab_eval_dfa_lofo_pair.py"],
    cwd="/content", env=env, stdout=log, stderr=subprocess.STDOUT,
    start_new_session=True,
)
print({"pid": process.pid, "log": "/content/dfa_lofo_pair.log",
       "result": "/content/dfa_lofo_pair/result.json"})
