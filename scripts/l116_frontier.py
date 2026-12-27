"""Post-hoc B oracle: did a win require splitting for this reversal?"""

import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l114_score import read
from l116_matched import NAMES, RUN
from l116_moves import geometry
from l116_run import BLOCKS, SEEDS
from l116_score import verified


def best_single(x, cap, amount, exact=False):
    """Best margin increase, allowing either sign, one pair per row."""
    if exact:
        valid = cap >= amount[:, None]
        check((valid.sum(1) >= 2).all(), 'No exact witness')
        high = np.where(valid, x, -np.inf).max(1)
        low = np.where(valid, x, np.inf).min(1)
        return amount * (high - low)
    # At each capacity threshold, the widest spread in its prefix is optimal.
    order = np.argsort(-cap, axis=1)
    v = np.take_along_axis(x, order, axis=1)
    budget = np.minimum(amount[:, None], np.take_along_axis(cap, order, axis=1))
    width = np.maximum.accumulate(v, 1) - np.minimum.accumulate(v, 1)
    return (width * budget).max(1)


def audit(f, cap, rows, moves, pair, single):
    left, right = rows[pair], rows[single]
    take = left & ~right
    ix = rows['ix'][take]
    where = (2 * ix[:, None] + [0, 1]).ravel()
    row = f['row'][where]
    w = f['q'][row]
    x = f['x'][where] / w
    gap = np.einsum('ij,ij->i', x, w) + f['alpha'] * f['lex'][ix].ravel()
    amount = abs(moves[row, NAMES.index(pair)]).sum(1) / 2.
    multiple = (gap + np.einsum('ij,ij->i', x, moves[row, NAMES.index(pair)]))
    check((multiple > 0.).all(), 'Different outcome')
    # Independent per-side B oracles, NOT policies for A or runtime.
    tied = pair != 'both'
    same = best_single(x, cap[row], amount, exact=True) if tied else None
    less = best_single(x, cap[row], amount)
    upper = best_single(x, .25 * w, amount)
    check((upper + 1.e-12 >= less).all(), 'Upper bound')
    if tied:
        check((less + 1.e-12 >= same).all(), 'Exact larger than flexible')

    def missing(delta, eps):
        return (gap + delta <= eps).reshape(-1, 2).any(1)

    return dict(ix=ix, group=rows['group'][take], new=~rows['frozen'][take],
                exact=missing(same, 1.e-12) if tied else np.zeros(len(ix), bool),
                flexible=missing(less, 1.e-12), necessary=missing(upper, -1.e-12),
                fragile=(abs(gap + less) < 1.e-12).reshape(-1, 2).any(1))


def summarize(records, groups):
    data = {k: np.concatenate([part[k] for part in records]) for k in records[0]}
    labels, count = np.unique(groups, return_counts=True)
    weight = 1. / count[np.searchsorted(labels, data['group'])] / len(labels)
    out = {}
    for tag in ('new', 'exact', 'flexible', 'necessary', 'fragile'):
        mask = data[tag]
        out[tag] = dict(cases=int(mask.sum()), distinct=len(np.unique(data['ix'][mask])),
                        groups=len(np.unique(data['group'][mask])), rate=float(weight[mask].sum()))
    return dict(better=len(weight), details=out)


def main():
    path = RUN / 'frontier.json'
    check(not path.exists(), 'Existing oracle')
    f = verified()
    cap = geometry(f['q'])[0]
    report = json.loads((RUN / 'report.json').read_text())
    sel = RUN / 'selection.json'
    check(digest(sel) == report['selection'], 'Selection drift')
    files = json.loads(sel.read_text())['files']
    result = {}
    for start, label in enumerate(('original', 'fresh')):
        name = label + '.npz'
        check(digest(RUN / name) == report['files'][name], 'Result drift')
        rows = read(RUN / name)
        tests = [('small', 'first'), ('common', 'large'), ('both', 'first')]
        records = {pair: [] for pair, _ in tests}
        offset = 0
        n = len(SEEDS) * len(BLOCKS)
        for i in range(start * n, (start + 1) * n):
            key = f'moves-{i}.npz'
            check(digest(RUN / key) == files[key], 'Movement drift')
            data = read(RUN / key)
            end = offset + len(data['ix'])
            block = {k: x[offset:end] for k, x in rows.items()}
            check(np.array_equal(block['ix'], data['ix']), 'Order')
            delta = data['delta'].astype('d')
            for pair, single in tests:
                records[pair].append(audit(f, cap, block, delta, pair, single))
            offset = end
        check(offset == len(rows['ix']), 'Coverage')
        result[label] = {k: summarize(v, rows['group']) for k, v in records.items()}
        for a, b in tests:
            stats = report['stats'][label]['sensitivity'][a + ':' + b]
            check(result[label][a]['better'] == stats['better'], 'Better count')
        # No exact comparison at the larger, potentially infeasible m2.
        del result[label]['both']['details']['exact']
        print(label, {k: v['details']['flexible']['cases'] for k, v in result[label].items()})
    bind(path, dict(panels=result, report=digest(RUN / 'report.json'), code=digest(Path(__file__))))


if __name__ == '__main__':
    main()
