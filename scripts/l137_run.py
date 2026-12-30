"""Measure where bank imitation stops helping retrieval, without changing weights."""

import argparse
from contextlib import chdir
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from l1_encode import bind, check, digest
from l15_slates import OUT, receipt
from l115_run import inputs
from l123_run import margins, prepare, universe
from l133_run import dense_tables, partition
from l136_imprint import SEED, imprint, unit, utility

PARENT = '03b9f1b0c51caf389e22019588ca8986a4dca8c795d7c154c571fb48fffa31c8'


def config():
    files = ['l1-37-transpose.md', 'l137_run.py', 'test_l137.py']
    check(digest(Path('../imprint-v136/results/fit.json')) == PARENT, 'Parent drift')
    return dict(files={f: digest(Path(__file__).with_name(f)) for f in files}, parent=PARENT)


def agreement(t, s):
    check(t.shape == s.shape and t.shape[1] >= 10, 'Axes')
    ranks, _ = unit(rankdata(t.T, axis=0))
    corr = utility(s.T, ranks)
    wanted = np.argsort(-t, axis=1, kind='stable')[:, :10]
    found = np.argsort(-s, axis=1, kind='stable')[:, :10]
    recall = (wanted[:, :, None] == found[:, None, :]).any(2).mean(1)
    return np.array([corr.sum(), recall.sum()])


def audit(m):
    teacher = m['teacher']
    f, s = m['frozen'], m['learned']
    result = {}
    for k, mask in [('right', teacher > 0.), ('wrong', teacher < 0.)]:
        a = f[mask] * teacher[mask]
        b = s[mask] * teacher[mask]
        result[k] = dict(n=len(a), before=int((a > 0.).sum()), after=int((b > 0.).sum()),
                         gain=int(((b > 0.) & (a <= 0.)).sum()),
                         loss=int(((b <= 0.) & (a > 0.)).sum()))
    result['ties'] = int((teacher == 0.).sum())
    return result


def replay(q, d, bm, matrix, probes, di, block):
    rng = np.random.default_rng(SEED + block)
    fit = np.ones(len(probes), bool)
    fit[rng.permutation(len(fit))[:len(fit) // 5]] = False
    perm = rng.permutation(fit.sum())
    delta = []
    summary = np.zeros((2, 2))
    for i in range(0, len(di), 32):
        ids = di[i:i + 32]
        source = (q[probes] @ d[ids].T).toarray() + bm(probes, ids)
        step, sums, _ = imprint(q[probes], d[ids], source, matrix(probes, ids), fit, perm, rng)
        summary += np.array([sums['frozen'], sums['learned']])
        delta.append(step['learned'])
    after = d[di].copy()
    after.data += np.concatenate(delta)
    return after, summary, probes[~fit], np.unique(q[probes[fit]].indices)


def run(small):
    db = prepare()
    with chdir('../exchange-v115'):
        src, f, raw, doc, lex = inputs()
    pairs, _, _ = universe(raw['rows'], raw['edges'].astype(int))
    index = np.unique(db['dual'])
    keys = pairs[index]
    check(np.array_equal(db['ids'], pairs[:, 1]), 'Key drift')
    folds = db['block'][index]
    links = db['links'][db['group'][index]]
    targets, matrix = dense_tables(keys)
    q, d = src[0][0].astype(float), doc.astype(float)

    def bm(a, b):
        return (src[2][0][a].astype(float) @ lex[b].astype(float).T).toarray() * float(f['alpha'])

    scores = {k: np.full(len(pairs), np.nan) for k in ('teacher', 'frozen', 'learned')}
    scores['teacher'][index] = targets
    stats = []
    capture = np.zeros((2, 2))
    support = np.zeros(2)
    total = 0
    for block in ([1] if small else np.unique(folds)):
        probes, di = partition(keys, folds, links, block)
        after, z, unused, seen = replay(q, d, bm, matrix, probes, di, block)
        capture += z
        total += len(di)
        held = index[folds == block]
        held_keys = pairs[held]
        info = dict(block=int(block), products=len(di))
        before = d[di]
        covered = before.copy()
        covered.data *= np.isin(covered.indices, seen)
        for name, rows in [('unused', unused), ('held', np.unique(held_keys[:, 0]))]:
            values = np.zeros((2, 2))
            for pos in range(0, len(rows), 32):
                ids = rows[pos:pos + 32]
                teacher = matrix(ids, di)
                lexical = bm(ids, di)
                for j, (tag, model) in enumerate([('frozen', before), ('learned', after)]):
                    v = (q[ids] @ model.T).toarray() + lexical
                    values[j] += agreement(teacher, v)
                    if name != 'held':
                        continue
                    loc = np.isin(held_keys[:, 0], ids)
                    r, c = held_keys[loc].T
                    at = np.searchsorted(ids, r), np.searchsorted(di, c)
                    scores[tag][held[loc]] = v[at]
                    if j == 0:
                        support[0] += (q[ids] @ covered.T).toarray()[at].sum()
                        support[1] += (v - lexical)[at].sum()
            info[name] = dict(n=len(rows), means=(values / len(rows)).tolist())
        stats.append(info)
        print(block, info['held'])
    ix = db['dual']
    if small:
        ix = ix[db['block'][ix[:, 0]] == 1]
    m = {k: margins(v, ix) for k, v in scores.items()}
    for v in m.values():
        check(np.isfinite(v).all(), 'Missing margin')
    with chdir('../imprint-v136'):
        parent = receipt('smoke' if small else 'fit')['scores']
    for j, key in enumerate(['frozen', 'learned']):
        check(np.allclose(capture[j] / total, parent['response'][key], atol=1.e-10, rtol=0.),
              'Response drift')
        check(int((m[key] > 0.).all(1).sum()) == parent['dual']['arms'][key]['wins'], 'Rank drift')
    unique = np.unique(ix.reshape(-1, 2), axis=0)
    result = dict(blocks=stats, support=support.tolist(), repeated=audit(m),
                  unique=audit({k: margins(v, unique) for k, v in scores.items()}))
    for key in ['frozen', 'learned']:
        result[key] = int(((m['teacher'] * m[key]) > 0.).all(1).sum())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('smoke', 'fit'))
    mode = parser.parse_args().mode
    dest = OUT / (mode + '.json')
    check(not dest.exists(), 'Existing receipt')
    setup = config()
    if mode == 'fit':
        check(receipt('smoke')['config'] == setup, 'Smoke drift')
    bind(dest, dict(config=setup, scores=run(mode == 'smoke')))


if __name__ == '__main__':
    main()
