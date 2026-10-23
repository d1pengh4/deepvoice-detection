"""Recover public source metadata before selecting audio; does not infer component labels."""
import hashlib
import json
from pathlib import Path
import subprocess

OUT = Path('_workspace/music_expansion')
SOURCES = {
    'sonics_card.md': 'https://huggingface.co/datasets/awsaf49/sonics/raw/main/README.md',
    'sonics_metadata.json': 'https://huggingface.co/datasets/awsaf49/sonics/resolve/main/metadata.json',
    'sonics_fake_songs.csv': 'https://huggingface.co/datasets/awsaf49/sonics/resolve/main/fake_songs.csv',
    'jamendo_tracks_resolved.tsv': 'https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/data/raw_30s_cleantags_50artists.tsv',
    'jamendo_readme.md': 'https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/README.md',
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = []
    for name, url in SOURCES.items():
        path = OUT / name
        try:
            if not path.exists():
                data = subprocess.check_output(['curl', '--fail', '--silent', '--show-error',
                                                '--location', '--max-time', '60', url])
                temporary = path.with_suffix(path.suffix + '.partial')
                temporary.write_bytes(data)
                temporary.replace(path)
            data = path.read_bytes()
            if name.endswith('.tsv') and b'\t' not in data[:4096]:
                raise ValueError('Expected TSV contents, possibly a symlink placeholder')
            if name.endswith('.json'):
                json.loads(data)
            row = {'path': str(path), 'url': url, 'bytes': len(data),
                   'sha256': hashlib.sha256(data).hexdigest(), 'status': 'downloaded'}
        except Exception as exc:
            row = {'path': str(path), 'url': url, 'status': 'failed', 'error': str(exc)}
        results.append(row)
        print(json.dumps(row), flush=True)
        (OUT / 'inventory.json').write_text(json.dumps(results, indent=2))
    if any(r['status'] == 'failed' for r in results):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
