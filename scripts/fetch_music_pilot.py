"""Fetch a bounded SONICS pilot with verified HTTP byte ranges and ZIP CRC.

Preserves paired generation IDs. Labels are song-level only until component audit.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile


class RemoteZip(io.RawIOBase):
    def __init__(self, url, size):
        self.url, self.size, self.pos = url, size, 0
        self.blocks = {}

    def seekable(self):
        return True

    def seek(self, offset, whence=0):
        self.pos = offset + (0 if whence == 0 else self.pos if whence == 1 else self.size)
        return self.pos

    def tell(self):
        return self.pos

    def read(self, n=-1):
        if n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        output = bytearray()
        block_size = 1024 * 1024
        while self.pos < end:
            start = self.pos // block_size * block_size
            stop = min(start + block_size, self.size) - 1
            if start not in self.blocks:
                r = subprocess.run(['curl', '-fsSL', '--max-time', '60', '--retry', '2',
                                    '--range', f'{start}-{stop}', '-D', '/dev/stderr', self.url],
                                   capture_output=True, check=True)
                ranges = re.findall(rb'content-range:\s*bytes (\d+)-(\d+)/(\d+)', r.stderr, re.I)
                if not ranges or tuple(map(int, ranges[-1])) != (start, stop, self.size):
                    raise ValueError('Server did not honor byte range')
                if len(r.stdout) != stop - start + 1:
                    raise ValueError('Truncated HTTP range')
                self.blocks[start] = r.stdout
            take = min(end, stop + 1) - self.pos
            output.extend(self.blocks[start][self.pos - start:self.pos - start + take])
            self.pos += take
        return bytes(output)


def main():
    base = Path('_workspace/music_expansion')
    target = base / 'pilot_audio'
    target.mkdir(exist_ok=True)
    mapping = json.loads((base / 'sonics_metadata.json').read_text())['file_mapping']
    selected = []
    groups = set()
    counts = {'suno': 0, 'udio': 0}
    with (base / 'sonics_fake_songs.csv').open() as handle:
        for r in csv.DictReader(handle):
            gen = r['source'].lower()
            name = r['filename'].removesuffix('.mp3')
            key = 'fake_songs/' + name + '.mp3'
            group = name.rsplit('_', 1)[0]
            if (gen not in counts or counts[gen] >= 8 or group in groups
                    or key not in mapping):
                continue
            if r['label'].lower() != 'full fake':
                continue
            groups.add(group)
            counts[gen] += 1
            selected.append({'filename': key, 'source_id': group, 'generator': gen,
                             'archive': mapping[key],
                             'algorithm': r['algorithm'], 'official_split': r['split'],
                             'song_fake': 1, 'component_label_status': 'unverified',
                             'license': 'CC-BY-NC-4.0'})
    if min(counts.values()) == 0:
        raise ValueError(f'No suitable pilot samples: {counts}')
    (base / 'pilot_selection.json').write_text(json.dumps(selected, indent=2))
    listing = json.loads(subprocess.check_output(['curl', '-fsSL', '--max-time', '60',
        'https://huggingface.co/api/datasets/awsaf49/sonics/tree/main/fake_songs?limit=30']))
    sizes = {r['path']: r['size'] for r in listing}
    from contextlib import ExitStack
    with ExitStack() as stack:
        archives = {}
        for row in selected:
            key = row['archive']
            if key not in archives:
                url = 'https://huggingface.co/datasets/awsaf49/sonics/resolve/main/' + key
                archives[key] = stack.enter_context(zipfile.ZipFile(RemoteZip(url, sizes[key])))
            archive = archives[key]
            info = archive.getinfo(row['filename'])
            if info.file_size > 32 * 1024 * 1024:
                raise ValueError('Pilot member exceeds size limit')
            path = target / Path(row['filename']).name
            if not path.exists():
                data = archive.read(info)
                path.write_bytes(data)
            row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            row['path'] = str(path)
            print(json.dumps(row), flush=True)
            (base / 'pilot_selection.json').write_text(json.dumps(selected, indent=2))


if __name__ == '__main__':
    main()
