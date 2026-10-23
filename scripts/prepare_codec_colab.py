"""Reassemble the chunked checkpoint and unpack codec evaluation sources."""
import hashlib
import tarfile
from pathlib import Path

with tarfile.open("/content/dv_codec_eval.tgz") as archive:
    archive.extractall("/content", filter="data")
parts = sorted(Path("/content").glob("part_aa*"))
if len(parts) != 16:
    raise RuntimeError(f"expected 16 checkpoint chunks, found {len(parts)}")
target = Path("/content/hardgate_v4_lofo/epoch_0.pt")
target.parent.mkdir(parents=True, exist_ok=True)
digest = hashlib.sha256()
with target.open("wb") as output:
    for part in parts:
        data = part.read_bytes()
        output.write(data)
        digest.update(data)
actual = digest.hexdigest()
expected = "14d200baf9e00252196824fc541f095439074467442b964901889d802a2c8fce"
if actual != expected:
    raise RuntimeError(f"checkpoint hash mismatch: {actual}")
print({"parts": len(parts), "bytes": target.stat().st_size, "sha256": actual})
