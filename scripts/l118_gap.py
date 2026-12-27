"""Post-hoc mechanism test: ordinary vs reversal edges, same frozen actions."""

import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT
from l111_eval import interval
from l114_score import read
from l117_steps import partition
from l118_repeat import NEW, RUN
from l118_run import BLOCKS, SEEDS, inputs
from l118_score import policies, responses, verified
from l118_sign import observe

NAMES = ('original', 'fit', 'vote', 'blind', 'shuffle')


def ordinary(db):
    """Exclude every reversal product pair regardless of query or order."""
    size = len(db['family'])

    def keys(pairs):
        a, b = pairs.astype(np.int64).T
        return np.minimum(a, b) * size + np.maximum(a, b)

    return ~np.isin(keys(db['pairs'][:, 1:]), keys(db['edges'][:, 2:]))


def totals(g, links, events, correct):
    keep = events > 0
    labels, idx = np.unique(g[keep], return_inverse=True)
    total = np.bincount(idx, weights=events[keep])
    check(len(total) > 0, 'No events')
    rates = np.column_stack([np.bincount(idx, weights=v[keep]) / total for v in correct.T])
    _, sizes = np.unique(links[np.unique(g)], return_counts=True)
    largest = np.unique(links[np.unique(g)])[sizes.argmax()]
    outside = links[labels] != largest
    return dict(events=int(events.sum()), groups=len(labels),
                correct=correct.sum(0).tolist(), mean=rates.mean(0).tolist(),
                excluding=rates[outside].mean(0).tolist() if outside.any() else None,
                fit_minus_original=interval(rates[:, 1] - rates[:, 0]))


def compare(f, db, data, mask, seeds, root):
    sel = json.loads((root / 'selection.json').read_text())
    report = json.loads((root / 'report.json').read_text())
    check(digest(root / 'selection.json') == report['selection'], 'Receipt drift')
    bins = {k: [] for k in ('ordinary', 'reversal', 'partner', 'other')}
    signs = []
    qn = len(f['q'])
    for rep, seed in enumerate(seeds):
        bucket, owner = partition(db, seed)
        pair_owner = partition(dict(family=db['family'],
                                    edges=np.column_stack([db['pairs'][:, 0], db['pairs']])), seed)[1]
        for k, pair in enumerate(BLOCKS):
            key = f'sign-{rep * len(BLOCKS) + k}.npz'
            check(digest(root / key) == sel['files'][key], key)
            d = read(root / key)
            check(np.array_equal(d['ix'], np.flatnonzero(owner == k)), 'Reversal split')
            take = np.flatnonzero(mask & (pair_owner == k))
            check(np.isin(bucket[db['pairs'][take, 1:]], pair).all(), 'Outside B')
            eligible = d['state'] >= 2
            move = d['up'], d['down'], d['mass']
            obs = observe(data, take, move)
            # If signs disagree, exactly one wins. u-v counts the
            # difference between positive and negative preferred signs.
            plus = (obs['n'] + obs['u'] - obs['v']) / 2.
            check((plus % 1 == 0.).all(), 'Nonintegral counts')
            bins['ordinary'].append(np.column_stack([obs['n'], plus]) * eligible[:, None])
            row, hits, _ = responses(f, d)
            pivot = hits[:, 0].reshape(-1, 2)[:, ::-1].ravel()
            live = (hits[:, 1] != hits[:, 2]) & eligible[row]
            for tag, use in [('reversal', live), ('partner', live & pivot), ('other', live & ~pivot)]:
                count = np.bincount(row[use], minlength=qn)
                positive = np.bincount(row[use & hits[:, 1]], minlength=qn)
                bins[tag].append(np.column_stack([count, positive]))
            p = policies(d)
            signs.append(np.column_stack([p[n] == 1 for n in NAMES]))
    signs = np.vstack(signs)
    group = np.tile(f['group'], len(seeds) * len(BLOCKS))
    out, rates = {}, {}
    for name, parts in bins.items():
        n, up = np.vstack(parts).T
        correct = np.where(signs, up[:, None], (n - up)[:, None])
        rates[name] = np.where(n[:, None] > 0, correct / np.maximum(1, n[:, None]), np.nan)
        out[name] = totals(group, f['links'], n, correct)
    for j, name in enumerate(NAMES):
        check(out['reversal']['correct'][j] == report['exposure'][name + '_correct'], 'Replay')
    check(out['partner']['events'] + out['other']['events'] == out['reversal']['events'], 'Pivot')
    a, b = rates['ordinary'], rates['reversal']
    keep = np.isfinite(a[:, 0] + b[:, 0])
    labels, idx = np.unique(group[keep], return_inverse=True)
    means = []
    for v in (a, b):
        row = np.column_stack([np.bincount(idx, weights=x[keep]) for x in v.T])
        means.append(row / np.bincount(idx)[:, None])
    out['paired'] = dict(folds=int(keep.sum()), groups=len(labels),
                         ordinary=means[0].mean(0).tolist(), reversal=means[1].mean(0).tolist(),
                         delta={k: interval(x) for k, x in zip(NAMES, (means[1] - means[0]).T)})
    return out


def main():
    path = RUN / 'gap.json'
    check(not path.exists(), 'Existing comparison')
    f = verified()
    _, db, data = inputs()
    check(np.array_equal(f['cap'], data['cap']) and np.array_equal(f['grid'], data['grid']),
          'Transport drift')
    mask = ordinary(db)
    panels = {}
    for label, seeds, root in [('main', SEEDS, OUT), ('repeat', NEW, RUN)]:
        panels[label] = compare(f, db, data, mask, seeds, root)
        print(label, panels[label]['paired'])
    bind(path, dict(panels=panels, names=list(NAMES), ordinary=int(mask.sum()),
                    source=digest(OUT / 'report.json'), repeat=digest(RUN / 'report.json'),
                    code=digest(Path(__file__))))


if __name__ == '__main__':
    main()
