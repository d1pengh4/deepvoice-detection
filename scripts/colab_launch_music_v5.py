#!/usr/bin/env python3
"""Assemble the uploaded music-v5 bundle and launch five-family LOFO detached."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile


BASE = Path("/content")
PARTS = sorted(BASE.glob("data_music3.part_*"))
ARCHIVE = BASE / "data_music3.tgz"
EXPECTED_SHA256 = "9bdf9b680414d596f69c0eba787f868ce7e5cd6e0281703b9ebd1138dad1e24f"

if len(PARTS) != 7:
    raise RuntimeError(f"expected 7 upload parts, found {len(PARTS)}: {PARTS}")

digest = hashlib.sha256()
with ARCHIVE.open("wb") as dst:
    for part in PARTS:
        with part.open("rb") as src:
            while chunk := src.read(8 * 1024 * 1024):
                dst.write(chunk)
                digest.update(chunk)

actual_sha256 = digest.hexdigest()
if actual_sha256 != EXPECTED_SHA256:
    raise RuntimeError(f"bundle SHA-256 mismatch: {actual_sha256}")

with tarfile.open(ARCHIVE, "r:gz") as bundle:
    bundle.extractall(BASE)

out_dir = BASE / "music_lofo_v5_out"
out_dir.mkdir(parents=True, exist_ok=True)
log_path = out_dir / "run.log"
env = os.environ.copy()
env.update({"OUT_DIR": str(out_dir), "EPOCHS": "60", "SEED": "0"})
with log_path.open("ab", buffering=0) as log:
    process = subprocess.Popen(
        [sys.executable, str(BASE / "colab_train_music_lofo.py")],
        cwd=BASE,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

(out_dir / "pid.txt").write_text(str(process.pid))
print(f"launched pid={process.pid} bundle_sha256={actual_sha256}")
