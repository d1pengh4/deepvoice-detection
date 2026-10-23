"""Verify downloaded experiment parts and extract the generated binary artifacts."""
import hashlib
import json
from pathlib import Path
import tarfile

parts_dir = Path('_workspace/music_clean_transfer')
destination = Path('_workspace/music_clean_results')
manifest = json.loads((parts_dir / 'manifest.json').read_text())
archive = parts_dir / 'music_clean_results.tgz'
whole = hashlib.sha256()
with archive.open('wb') as output:
    for part in manifest['parts']:
        path = parts_dir / ('part_' + part['name'].rsplit('_', 1)[1])
        chunk = path.read_bytes()
        assert len(chunk) == part['bytes']
        assert hashlib.sha256(chunk).hexdigest() == part['sha256'], path
        whole.update(chunk)
        output.write(chunk)
assert whole.hexdigest() == manifest['archive_sha256']
with tarfile.open(archive) as bundle:
    bundle.extractall(destination, filter='data')
assert all((destination / name).is_file() for name in manifest['files'])
print(f'PASS: {len(manifest["parts"])} parts, archive SHA-256 and {len(manifest["files"])} recovered artifacts')
