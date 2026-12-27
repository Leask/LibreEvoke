"""Explainable regret accounting, not an oracle estimate for deployment."""

import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l114_score import read
from l114_stability import recurrence
from l115_moves import candidates
from l115_repeats import REPS, RUN, original_bank, setup
from l115_run import BLOCKS, SEEDS
from l115_score import outcomes, summary, verified


def ceiling(f, banks):
    """Best feasible gap separately per side. Different opponents may disagree."""
    row, q = f['row'], f['q']
    x = f['x'] / q[row]
    gap = np.einsum('ij,ij->i', x, q[row]) + f['alpha'] * f['lex'].ravel()
    best = gap.copy()
    for n, bank in enumerate(banks):
        _, (i, j, di, dj) = candidates(q[n], q[n] * 0., *bank, True)
        if len(i):
            sl = np.flatnonzero(row == n)
            a = x[sl]
            best[sl] += np.maximum(0., (a[:, i] * di + a[:, j] * dj).max(1))
    return (best > 0.).reshape(-1, 2).all(1)


def attribute(base, proposed, accepted, reachable):
    """Partition initially wrong rows; keep new damage on a separate ledger."""
    frozen = base.all(1)
    offer = (base | proposed).all(1)
    kept = (base | accepted).all(1)
    win = accepted.all(1)
    check(not ((offer & ~reachable) | (kept & ~offer)).any(), 'Invalid ceiling')
    parts = dict(unreachable=~reachable, no_proposal=reachable & ~offer,
                 vetoed=offer & ~kept, failed_veto=kept & ~win & ~frozen,
                 rescued=win & ~frozen)
    check(np.array_equal(sum(v.astype(int) for v in parts.values()), (~frozen).astype(int)),
          'Incomplete attribution')
    return dict(**parts, damaged=frozen & ~win)


def summarize_regret(scores, side, reach, group):
    idx = scores['ix']
    old, proposed, accepted = [side[k].reshape(-1, 2) for k in ('old', 'side_forced', 'side_backed')]
    check(np.array_equal(old.all(1), scores['frozen']), 'Baseline')
    check(np.array_equal(accepted.all(1), scores['backed']), 'Decision')
    parts = attribute(old, proposed, accepted, reach[idx])
    order = np.lexsort((idx, scores['split']))
    shape = -1, len(group)
    frozen = scores['frozen'][order].reshape(shape)
    moved = scores['backed'][order].reshape(shape)
    check((idx[order].reshape(shape) == np.arange(len(group))).all(), 'Missing reversal')
    _, inv, counts = np.unique(group, return_inverse=True, return_counts=True)
    w = 1. / (len(counts) * counts[inv[idx]] * len(moved))
    return dict(n=len(idx), wrong=int((~frozen).sum()), reachable=int(reach.sum() - frozen[0].sum()),
                repeated=recurrence(frozen, moved),
                counts={k: int(v.sum()) for k, v in parts.items()},
                macro={k: float(w @ v) for k, v in parts.items()})


def main():
    check(not (RUN / 'report.json').exists(), 'Already scored')
    r = json.loads((RUN / 'selection.json').read_text())
    check(digest(RUN / 'lock.json') == r['lock'], 'Repeat digest')
    check(setup() == json.loads((RUN / 'lock.json').read_text()), 'Repeat code')
    f = verified()
    for path, sha in r['files'].items():
        check(digest(RUN / path) == sha, 'Repeat drift')
    parts = []
    for i in range(len(REPS) * len(BLOCKS)):
        d = read(RUN / f'actions-{i}.npz')
        scores, side = outcomes(f, d, 'direct')
        scores['split'] = np.full(len(d['ix']), 3 * (i // len(BLOCKS)))
        parts.append((scores, side))
    scores, side, stats = summary(parts, f['links'])
    check(len(scores['ix']) == len(REPS) * len(f['g']), 'Repetitions')
    for key, sha in receipt('report')['files'].items():
        check(digest(OUT / key) == sha, key)
    joint, singles = (read(OUT / ('direct-' + k + '.npz')) for k in ('joint', 'side'))
    reach = ceiling(f, original_bank(f))
    panels = {}
    for label, a, b, n in [('primary', joint, singles, len(SEEDS)), ('repeat', scores, side, len(REPS))]:
        check(len(np.unique(a['split'])) == n, 'Split count')
        panels[label] = summarize_regret(a, b, reach, f['g'])
    files = {}
    for name, data in [('joint', scores), ('side', side), ('bound', dict(reachable=reach))]:
        path = RUN / (name + '.npz')
        check(not path.exists(), 'Existing diagnostic')
        np.savez_compressed(path, **data)
        files[path.name] = digest(path)
    bind(RUN / 'report.json', dict(code=digest(Path(__file__)), selection=digest(RUN / 'selection.json'),
                                   stats=stats, panels=panels, files=files))
    print(stats['comparisons']['backed:anchor'], panels['repeat']['counts'])


if __name__ == '__main__':
    main()
