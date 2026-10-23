"""Score labeled component predictions with the official EER convention.

Input CSV columns: id,label,has_voice,has_music,voice_fake,music_fake,
FILE_FAKE_PROB,VOICE_FAKE_PROB,MUSIC_FAKE_PROB,VOICE_PRESENT_PROB,MUSIC_PRESENT_PROB.
Requires both classes per evaluated metric; missing/invalid data is an error.
"""
import argparse
import csv
import json

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def binary(values):
    x = np.asarray(values, dtype=float)
    if not np.isfinite(x).all() or not set(x).issubset({0., 1.}):
        raise ValueError('Labels must be binary')
    return x.astype(int)


def score_rows(rows):
    ids = [r['id'] for r in rows]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Empty data or duplicate IDs')
    out = {}
    for axis, truth, presence in [('FILE', 'label', None), ('VOICE', 'voice_fake', 'has_voice'),
                                  ('MUSIC', 'music_fake', 'has_music')]:
        subset = rows if presence is None else [r for r in rows if binary([r[presence]])[0]]
        y = binary([r[truth] for r in subset])
        p = np.asarray([r[axis + '_FAKE_PROB'] for r in subset], dtype=float)
        if set(y) != {0, 1} or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f'Invalid {axis} scores or missing class')
        fpr, tpr, _ = roc_curve(y, p, drop_intermediate=False)
        fnr = 1 - tpr
        i = np.argmin(abs(fpr - fnr))
        out[axis + '_EER'] = float((fpr[i] + fnr[i]) / 2)
        out[axis + '_N'] = len(y)
    for axis in ('VOICE', 'MUSIC'):
        y = binary([r['has_' + axis.lower()] for r in rows])
        p = np.asarray([r[axis + '_PRESENT_PROB'] for r in rows], dtype=float)
        if set(y) != {0, 1} or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
            raise ValueError(f'Invalid {axis} presence scores or missing class')
        out[axis + '_AUC'] = float(roc_auc_score(y, p))
    out['ADS'] = sum(w * (1 - out[a + '_EER']) for a, w in [('FILE', .5), ('VOICE', .2), ('MUSIC', .3)])
    out['CPS'] = (out['VOICE_AUC'] + out['MUSIC_AUC']) / 2
    out['score'] = .9 * out['ADS'] + .1 * out['CPS']
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv')
    args = parser.parse_args()
    with open(args.csv, encoding='utf-8-sig') as handle:
        print(json.dumps(score_rows(list(csv.DictReader(handle))), indent=2))
