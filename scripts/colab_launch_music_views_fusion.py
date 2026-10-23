#!/usr/bin/env python3
"""Assemble uploaded diagnostic bundles and launch paired music validation."""

import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tarfile


BASE = Path("/content")


def assemble(pattern, output_name, expected_count, expected_sha256):
    parts = sorted(BASE.glob(pattern))
    if len(parts) != expected_count:
        raise RuntimeError(f"{pattern}: expected {expected_count} parts, found {len(parts)}")
    output = BASE / output_name
    digest = hashlib.sha256()
    with output.open("wb") as destination:
        for part in parts:
            with part.open("rb") as source:
                while chunk := source.read(8 * 1024 * 1024):
                    destination.write(chunk)
                    digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected_sha256:
        raise RuntimeError(f"{output_name}: SHA-256 mismatch {actual}")
    return output


data_archive = assemble(
    "data_music3.part_*",
    "data_music3.tgz",
    7,
    "9bdf9b680414d596f69c0eba787f868ce7e5cd6e0281703b9ebd1138dad1e24f",
)
asset_archive = assemble(
    "assets.part_*",
    "music_diag_assets.tgz",
    5,
    "0af468b020e7e2eac29529b78bb45dc34cedd7693d7b1f82e821f12c19ffec2b",
)
for archive in (data_archive, asset_archive):
    with tarfile.open(archive, "r:gz") as bundle:
        bundle.extractall(BASE)

out_dir = BASE / "music_views_fusion_out"
out_dir.mkdir(parents=True, exist_ok=True)
log_path = out_dir / "run.log"
env = os.environ.copy()
env["OUT_DIR"] = str(out_dir)
with log_path.open("ab", buffering=0) as log:
    process = subprocess.Popen(
        [sys.executable, str(BASE / "colab_validate_music_views_fusion.py")],
        cwd=BASE,
        env=env,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
(out_dir / "pid.txt").write_text(str(process.pid))
print(f"launched pid={process.pid}")
