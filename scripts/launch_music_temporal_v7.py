"""Run through colab exec after all five data parts are uploaded."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import tarfile

base = Path('/content')
parts = [base / f'v7_part_a{x}' for x in 'abcde']
assert all(p.exists() for p in parts), 'Incomplete upload'
archive = base / 'v7_data.tgz'
with archive.open('wb') as out:
    digest = hashlib.sha256()
    for p in parts:
        with p.open('rb') as handle:
            while block := handle.read(1024 * 1024):
                out.write(block)
                digest.update(block)
assert digest.hexdigest() == '8ecea82f015ccf33f35dcea8e22207490aac24462bd18114bc94172f7569df09', 'Upload checksum mismatch'
with tarfile.open(archive) as tf:
    tf.extractall(base, filter='data')
out = base / 'music_temporal_v7'
out.mkdir(exist_ok=True)
with (out / 'run.log').open('ab') as log:
    process = subprocess.Popen([sys.executable, '-u', str(base / 'colab_music_temporal_v7.py')],
                               cwd=base, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
(out / 'pid.txt').write_text(str(process.pid))
print(json.dumps({'pid': process.pid, 'log': str(out / 'run.log')}))
