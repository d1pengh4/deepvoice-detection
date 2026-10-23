"""Recover scores and feature caches without repeating Demucs or MERT inference."""
import hashlib
import json
from pathlib import Path
import tarfile

out = Path('/content/music_views_fusion_out')
assert json.loads((out / 'result.json').read_text())['stage'] == 'done'
archive = Path('/content/music_clean_results.tgz')
files = [p for p in out.iterdir() if p.is_file()]
files += sorted((out / 'cache').glob('mert_*.npy'))
with tarfile.open(archive, 'w:gz', compresslevel=1) as bundle:
    for path in files:
        bundle.add(path, arcname=str(path.relative_to(out)))
parts = []
whole_hash = hashlib.sha256()
with archive.open('rb') as handle:
    index = 0
    while chunk := handle.read(32 * 1024 * 1024):
        path = Path(f'/content/music_clean_results.part_{index:03d}')
        path.write_bytes(chunk)
        whole_hash.update(chunk)
        parts.append({'name': path.name, 'bytes': len(chunk), 'sha256': hashlib.sha256(chunk).hexdigest()})
        index += 1
manifest = {'archive_sha256': whole_hash.hexdigest(), 'parts': parts,
            'files': [str(p.relative_to(out)) for p in files]}
Path('/content/music_clean_results_manifest.json').write_text(json.dumps(manifest, indent=2))
print(json.dumps({'parts': len(parts), 'bytes': archive.stat().st_size, 'sha256': whole_hash.hexdigest()}))
