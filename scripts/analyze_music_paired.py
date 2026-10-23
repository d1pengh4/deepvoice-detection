"""Paired source-cluster bootstrap of saved LOFO predictions (screening only)."""
import argparse
import json
from pathlib import Path
import numpy as np


def eer(scores, labels, weights=None):
    scores, labels = np.asarray(scores), np.asarray(labels)
    weights = np.ones(len(scores)) if weights is None else np.asarray(weights)
    order = np.argsort(scores, kind='stable')
    s, y, w = scores[order], labels[order], weights[order]
    starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    pos, neg = w * (y == 1), w * (y == 0)
    if pos.sum() == 0 or neg.sum() == 0:
        return float('nan')
    fn = np.r_[0, np.cumsum(pos)][starts] / pos.sum()
    fp = 1 - np.r_[0, np.cumsum(neg)][starts] / neg.sum()
    i = np.argmin(np.abs(fp - fn))
    return float((fp[i] + fn[i]) / 2)


def analyze(directory, repeats=1000):
    folds = []
    for path in sorted(directory.glob('raw_*.npz')):
        with np.load(path) as raw:
            ix = raw['test_indices']
            candidates = [k for k in raw.files if k not in
                          {'labels', 'groups', 'inner_train', 'inner_val', 'calibration', 'test_indices'}]
            folds.append(dict(name=path.stem, y=raw['labels'][ix], groups=raw['groups'][ix],
                              scores={k: raw[k][ix] for k in candidates}))
    if len(folds) != 4:
        raise ValueError(f'Expected four completed folds; got {len(folds)}')
    real_groups = np.unique(folds[0]['groups'][folds[0]['y'] == 0])
    rng = np.random.default_rng(7103)
    differences = {k: [] for k in candidates}
    for _ in range(repeats):
        # Reuse the same real-source resample across folds; do not treat it as four independent sets.
        counts = rng.multinomial(len(real_groups), np.ones(len(real_groups)) / len(real_groups))
        real_weights = dict(zip(real_groups, counts))
        fold_eers = {k: [] for k in candidates}
        for fold in folds:
            fake_groups = np.unique(fold['groups'][fold['y'] == 1])
            fc = rng.multinomial(len(fake_groups), np.ones(len(fake_groups)) / len(fake_groups))
            weights_by_source = real_weights | dict(zip(fake_groups, fc))
            weights = np.array([weights_by_source[g] for g in fold['groups']])
            for k, scores in fold['scores'].items():
                fold_eers[k].append(eer(scores, fold['y'], weights))
        baseline = np.mean(fold_eers['mert_stem'])
        for k in candidates:
            differences[k].append(float(np.mean(fold_eers[k]) - baseline))
    return {
        'scope': 'Music screening vs same-fold MERT stem; not v4 or leaderboard validation',
        'bootstrap_unit': 'source track; shared real resampling across folds',
        'repeats': repeats,
        'candidates': {k: {
            'macro_eer': float(np.mean([eer(f['scores'][k], f['y']) for f in folds])),
            'delta_eer_ci95_vs_stem': np.quantile(v, [.025, .975]).tolist(),
            'note': 'Exploratory interval; multiple candidate selection is not corrected',
        } for k, v in differences.items()},
    }


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('directory', type=Path)
    parser.add_argument('--repeats', type=int, default=1000)
    args = parser.parse_args()
    print(json.dumps(analyze(args.directory, args.repeats), indent=2))
