"""Repeat the corrected diagnostic heads on cached features, seeds 1 and 2.

Uses the exact evaluation tail of the checked-in diagnostic to avoid divergent logic.
"""
import ast
import json
from pathlib import Path
import hashlib
import numpy as np
import torch
import torch.nn as nn

base = Path('/content/music_views_fusion_out')
rows = json.loads((base / 'rows.json').read_text())
with np.load(base / 'sonics_scores.npz') as z:
    sonics_full, sonics_stem = z['full'], z['stem']
mert_full = np.load(base / 'cache/mert_full.npy')
mert_stem = np.load(base / 'cache/mert_stem.npy')
tree = ast.parse(Path('/content/colab_validate_music_views_fusion.py').read_text())
start = next(i for i, node in enumerate(tree.body) if isinstance(node, ast.Assign)
             and any(isinstance(t, ast.Name) and t.id == 'labels' for t in node.targets))
code = compile(ast.Module(body=tree.body[start:], type_ignores=[]), '<cached-head-evaluation>', 'exec')

def save_state():
    tmp = RESULT.with_suffix('.tmp')
    tmp.write_text(json.dumps(state, indent=2))
    tmp.replace(RESULT)

def log(message):
    print(f'[seed={SEED}] {message}', flush=True)

DEVICE = 'cuda'
EPOCHS = 60
FAKE_GENS = {'musicgen','audioldm1','audioldm2','stableaudio'}
for SEED in (1, 2):
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT = Path(f'/content/music_clean_seed_{SEED}')
    OUT.mkdir(exist_ok=True)
    RESULT = OUT / 'result.json'
    state = {'stage': 'cached_head_repeats', 'seed': SEED}
    exec(code, globals())
    print(json.dumps({'seed': SEED, 'summary': state['summary'], 'gate': state['gate']}), flush=True)
