"""One-shot Colab launcher body; execute with `colab exec -f`."""
import os
import subprocess
import tarfile

import uroman  # Fail before launching if Korean VITS preprocessing is unavailable.

with tarfile.open("/content/dv_lofo_bundle.tgz") as archive:
    archive.extractall("/content", filter="data")

env = os.environ.copy()
env.update({
    "HOLDOUT_FAMILY": "speechify",
    "N_TRAIN": "5000",
    "N_VAL": "1200",
    "N_KO": "1000",
    "EXT_PER_FAMILY": "100",
    "EXT_REAL_TRAIN": "500",
    "EXT_REAL_CAL": "150",
    "EXT_REAL_VAL": "200",
    "EXT_REPEAT": "3",
    # Epoch 1 was the strongest in the first run; three epochs reproduce it
    # while avoiding two costly overfitting epochs.
    "EPOCHS": "1",
    "BATCH": "8",
    "ACCUM": "2",
})
log = open("/content/lofo.log", "w")
process = subprocess.Popen(
    ["python", "-u", "/content/scripts/colab_finetune_v4_lofo.py"],
    cwd="/content", env=env, stdout=log, stderr=subprocess.STDOUT,
    start_new_session=True,
)
print({"pid": process.pid, "log": "/content/lofo.log",
       "result": "/content/hardgate_v4_lofo/result.json"})
