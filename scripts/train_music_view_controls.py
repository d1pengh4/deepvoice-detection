"""Independent full/stem training controls using recovered features.

This measures view-matched heads, not the deployed ensemble or leaderboard.
Uses the same source partitions as the earlier diagnostic; never alters its results.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_curve
from torch import nn


def eer(y, score):
    if set(np.unique(y)) != {0, 1} or not np.isfinite(score).all():
        raise ValueError('EER requires finite scores and both classes')
    fpr, tpr, _ = roc_curve(y, score, drop_intermediate=False)
    fnr = 1 - tpr
    i = np.argmin(np.abs(fpr - fnr))
    return float((fpr[i] + fnr[i]) / 2)


def bucket(group):
    return int(hashlib.md5(group.encode()).hexdigest(), 16) % 100


class Head(nn.Module):
    def __init__(self, layers, features):
        super().__init__()
        self.layer_weights = nn.Parameter(torch.ones(layers) / layers)
        self.mlp = nn.Sequential(nn.LayerNorm(features), nn.Dropout(.3),
                                 nn.Linear(features, 256), nn.GELU(),
                                 nn.Dropout(.3), nn.Linear(256, 1))

    def forward(self, x):
        return self.mlp((x * self.layer_weights.softmax(0)[None, :, None]).sum(1)).flatten()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache', type=Path, default=Path('_workspace/music_clean_results'))
    p.add_argument('--out', type=Path, default=Path('_workspace/music_view_controls'))
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    rows = json.loads((a.cache / 'rows.json').read_text())
    y = np.asarray([r['fake'] for r in rows])
    groups = np.asarray([r['orig'] for r in rows])
    gens = np.asarray([r['gen'] for r in rows])
    real_test = (y == 0) & np.asarray([bucket(g) >= 72 for g in groups])
    inner = np.asarray([bucket('inner:' + g) for g in groups])
    features = {v: torch.from_numpy(np.load(a.cache / 'cache' / f'mert_{v}.npy')).float().to(a.device)
                for v in ('full', 'stem')}
    labels = torch.tensor(y, dtype=torch.float32, device=a.device)
    result = {'scope': 'independent view-matched head diagnostic, not deployed v4/v6',
              'epochs': a.epochs, 'seeds': a.seeds, 'folds': [],
              'limitations': 'Existing explored corpus; no fresh external or mixed-component test.'}
    for seed in a.seeds:
        for holdout in sorted(set(gens[y == 1])):
            test = np.flatnonzero(real_test | ((y == 1) & (gens == holdout)))
            pool = ~real_test & ~((y == 1) & (gens == holdout))
            train = np.flatnonzero(pool & (inner < 50))
            val = np.flatnonzero(pool & (inner >= 70))
            cal = np.flatnonzero(pool & (inner >= 50) & (inner < 70))
            splits = [train, val, cal, test]
            for i, x in enumerate(splits):
                assert set(y[x]) == {0, 1}
                for z in splits[i + 1:]:
                    assert not set(groups[x]) & set(groups[z])
            for view in ('full', 'stem'):
                torch.manual_seed(seed)
                rng = np.random.default_rng(seed)
                x = features[view]
                model = Head(x.shape[1], x.shape[2]).to(a.device)
                opt = torch.optim.Adam(model.parameters(), lr=.001, weight_decay=.0005)
                best, saved, best_epoch = float('inf'), None, None
                for epoch in range(a.epochs):
                    model.train()
                    order = rng.permutation(train)
                    for start in range(0, len(order), 64):
                        idx = order[start:start + 64]
                        opt.zero_grad()
                        nn.functional.binary_cross_entropy_with_logits(model(x[idx]), labels[idx]).backward()
                        opt.step()
                    model.eval()
                    with torch.no_grad():
                        score = model(x[val]).sigmoid().cpu().numpy()
                    value = eer(y[val], score)
                    if value < best:
                        best, best_epoch = value, epoch
                        saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(saved)
                model.eval()
                with torch.no_grad():
                    scores = {v: model(f).sigmoid().cpu().numpy() for v, f in features.items()}
                threshold = np.quantile(scores[view][cal[y[cal] == 0]], .95)
                fold = {'seed': seed, 'holdout': holdout, 'train_view': view,
                        'best_epoch': best_epoch, 'inner_eer': best,
                        'test_eer': {v: eer(y[test], s[test]) for v, s in scores.items()},
                        'real_fp': float((scores[view][test[y[test] == 0]] >= threshold).mean())}
                result['folds'].append(fold)
                np.savez(a.out / f'{seed}_{holdout}_{view}.npz', labels=y, groups=groups,
                         train=train, val=val, calibration=cal, test=test, **scores)
                print(json.dumps(fold), flush=True)
                tmp = a.out / 'result.tmp'
                tmp.write_text(json.dumps(result, indent=2))
                tmp.replace(a.out / 'result.json')
    result['stage'] = 'done'
    result['matched_macro_eer'] = {v: float(np.mean([f['test_eer'][v] for f in result['folds']
                                                   if f['train_view'] == v])) for v in features}
    (a.out / 'result.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result['matched_macro_eer']), flush=True)


if __name__ == '__main__':
    main()
