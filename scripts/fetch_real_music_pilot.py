"""Fetch an artist-disjoint real pilot from the Song Describer audio archive.

Keeps license/source metadata; uses only CC-BY/CC-BY-SA recordings for derived mixes.
The pilot is external evaluation only, never training data.
"""
import csv
import hashlib
import io
import json
from pathlib import Path
import re
import subprocess
import zipfile
from fetch_music_pilot import RemoteZip


def main():
    base = Path('_workspace/music_expansion')
    target = base / 'real_pilot_audio'
    target.mkdir(exist_ok=True)
    prefix = 'https://zenodo.org/api/records/10072001/files/'
    for name in ('audio_metadata.tsv', 'audio_licenses.txt'):
        path = base / name
        if not path.exists():
            path.write_bytes(subprocess.check_output(['curl', '-fsSL', '--max-time', '60', prefix + name + '/content']))
    artists = {}
    for row in csv.reader(io.StringIO((base / 'audio_metadata.tsv').read_text()), delimiter='\t'):
        artists[int(row[0].split('_')[1])] = row[1]
    selected, seen = [], set()
    for block in (base / 'audio_licenses.txt').read_text().split('--'):
        lines = block.strip().splitlines()
        if len(lines) < 3:
            continue
        licenses = re.findall(r'https?://creativecommons.org/licenses/(by(?:-sa)?)/[^\s]+', lines[2])
        if not licenses:
            continue
        filename = lines[0]
        artist = artists.get(int(Path(filename).stem))
        if artist is None or artist in seen:
            continue
        seen.add(artist)
        selected.append({'filename': filename, 'source_id': 'jamendo:' + Path(filename).stem,
                         'artist_id': artist, 'license_statement': lines[2], 'attribution': lines[1],
                         'song_fake': 0, 'role': 'external_evaluation_only'})
        if len(selected) == 16:
            break
    if len(selected) != 16:
        raise ValueError(f'Only {len(selected)} eligible artists')
    url = prefix + 'audio.zip/content'
    with zipfile.ZipFile(RemoteZip(url, 3318019617)) as archive:
        names = archive.namelist()
        for row in selected:
            matches = [n for n in names if n == row['filename'] or n.endswith('/' + row['filename'])]
            if len(matches) != 1:
                raise ValueError('Ambiguous archive member')
            info = archive.getinfo(matches[0])
            if info.file_size > 64 * 1024 * 1024:
                raise ValueError('Member too large')
            path = target / Path(row['filename']).name
            if not path.exists():
                path.write_bytes(archive.read(info))
            row['path'] = str(path)
            row['sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
            print(json.dumps(row), flush=True)
            (base / 'real_pilot_selection.json').write_text(json.dumps(selected, indent=2))


if __name__ == '__main__':
    main()
