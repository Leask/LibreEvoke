"""Exact hindsight bounds on B with one decision per query and fold."""

import json
from pathlib import Path

import numpy as np

from l1_encode import bind, check, digest
from l111_eval import interval
from l114_score import read
from l117_score import verified
from l117_witness import ARMS, BLOCKS, NEW, RUN

OPTIONS = dict(binary=[0, 2], forward=[0, 1, 2], signed=[0, 1, 2, 3, 4])


def optimum(ids, hits):
    """Max-sum elimination of small factors. Return only an upper score."""
    width = hits.shape[1]
    factors = []
    total = peak = 0
    for pair, side in zip(ids.reshape(-1, 2), hits.reshape(-1, 2, width)):
        if not side.any(1).all():
            continue
        active = ~side.all(1)
        keys = tuple(pair[active])
        if not keys:
            total += 1
        elif len(keys) == 1:
            factors.append((keys, side[active][0].astype(int)))
        else:
            a, b = np.argsort(pair)
            matrix = np.outer(side[a], side[b])
            factors.append(((pair[a], pair[b]), matrix.astype(int)))
    while factors:
        neighbors = {}
        for keys, _ in factors:
            for key in keys:
                neighbors.setdefault(key, set()).update(keys)
        v = min(neighbors, key=lambda k: (len(neighbors[k]), k))
        scope = tuple(sorted(neighbors[v]))
        peak = max(peak, len(scope))
        check(width ** len(scope) <= 1000000, 'Factor too large')
        joined = np.zeros((width,) * len(scope), int)
        keep = []
        for keys, values in factors:
            if v not in keys:
                keep.append((keys, values))
                continue
            joined += values.reshape(tuple(width if k in keys else 1 for k in scope))
        rest = tuple(k for k in scope if k != v)
        best = joined.max(axis=scope.index(v))
        if rest:
            keep.append((rest, best))
        else:
            total += int(best)
        factors = keep
    return total, peak


def calculate(f, ix, move):
    where = (2 * ix[:, None] + [0, 1]).ravel()
    row = f['row'][where]
    ids = row.reshape(-1, 2)
    check((ids[:, 0] != ids[:, 1]).all(), 'Self edge')
    g = f['g'][ix]
    check(np.array_equal(f['group'][row], np.repeat(g, 2)), 'Joined components')
    q = f['q'][row]
    x = f['x'][where] / q
    gap = np.einsum('ij,ij->i', x, q) + f['alpha'] * f['lex'][ix].ravel()
    up, down, amount, state = move[row].T
    i = np.arange(len(row))
    slope = x[i, up.astype(int)] - x[i, down.astype(int)]
    delta = np.where(state >= 2, slope * amount, 0.)
    scores = gap[:, None] + delta[:, None] * [0., .5, 1., -1., -.5]
    hits = scores > 0.
    # Re-evaluate rounding-sensitive scores using the primary scoring order.
    for j, factor in enumerate([0., .5, 1., -1., -.5]):
        k = i[abs(scores[:, j]) < 1.e-12]
        w = q[k].copy()
        size = np.where(state[k] >= 2, amount[k] * factor, 0.)
        w[np.arange(len(k)), up[k].astype(int)] += size
        w[np.arange(len(k)), down[k].astype(int)] -= size
        hits[k, j] = (np.einsum('ij,ij->i', x[k], w) + f['alpha'] * f['lex'][ix].ravel()[k]) > 0.
    fixed = hits[:, 0].reshape(-1, 2).all(1)
    peak = 0
    output = {}
    for name, cols in OPTIONS.items():
        h = hits[:, cols]
        upper = h.any(1).reshape(-1, 2).all(1)
        output[name + '_loose'] = upper
        live = upper & ~h.all(1).reshape(-1, 2).all(1)
        gain = np.zeros(f['g'].max() + 1, int)
        for key in np.unique(g[live]):
            take = live & (g == key)
            value, width = optimum(ids[take], h[np.repeat(take, 2)])
            gain[key] = value - fixed[take].sum()
            peak = max(peak, width)
        output[name] = gain
    check(np.array_equal(output['binary_loose'], output['forward_loose']), 'Interior only win')
    check(((output['binary'] >= 0) & (output['binary'] <= output['forward'])
           & (output['forward'] <= output['signed'])).all(), 'Nested optima')
    return output, peak


def main():
    dest = RUN / 'bound.json'
    check(not dest.exists(), 'Existing bounds')
    f = verified()
    report = json.loads((RUN / 'report.json').read_text())
    check(digest(RUN / 'selection.json') == report['selection'], 'Selection drift')
    sel = json.loads((RUN / 'selection.json').read_text())
    keys, counts = np.unique(f['g'], return_counts=True)
    results = {}
    for j, arm in enumerate(ARMS):
        name = arm + '.npz'
        check(digest(RUN / name) == report['files'][name], 'B panel drift')
        panel = read(RUN / name)
        shape = (len(NEW), len(keys))
        values = {key: np.zeros(shape, int) for key in OPTIONS}
        offset = peak = 0
        for i in range(len(NEW) * len(BLOCKS)):
            file = f'witness-{i}.npz'
            check(digest(RUN / file) == sel['files'][file], 'Action drift')
            d = read(RUN / file)
            take = slice(offset, offset + len(d['ix']))
            check(np.array_equal(panel['ix'][take], d['ix']), 'Order')
            out, width = calculate(f, d['ix'], d['moves'][j])
            peak = max(peak, width)
            for k in ('forward', 'signed'):
                check(np.array_equal(out[k + '_loose'], panel[k + '_bound'][take]), 'Loose drift')
            for k in OPTIONS:
                values[k][i // len(BLOCKS)] += out[k][keys]
            offset = take.stop
        check(offset == len(panel['ix']), 'Coverage')
        values['half_extra'] = values['forward'] - values['binary']
        values['sign_extra'] = values['signed'] - values['forward']
        results[arm] = dict(peak=peak)
        for k, x in values.items():
            results[arm][k] = dict(total=int(x.sum()), groups=int((x.sum(0) > 0).sum()),
                                   **interval(x.mean(0) / counts))
        print(arm, results[arm]['half_extra'], results[arm]['sign_extra'])
    bind(dest, dict(report=digest(RUN / 'report.json'), results=results, code=digest(Path(__file__))))


if __name__ == '__main__':
    main()
