"""Train and freeze all supervised indices before inspecting readout labels."""

import json
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_answer_prior import HEADS, features, fit, multipliers, statistics
from l2_antique import DOC, LABEL, QUERY, texts
import l2_antique_encode as encoding
from l2_fiqa import bm25
from l2_fiqa_run import ROOT, matrix, parent, run


def source():
    home, _ = parent('j6401', encoding.SOURCE)
    folder = ROOT / 'results' / 'j6402'
    pin = json.loads((folder / 'done.json').read_text())['receipt']
    base, receipt = parent('j6402', pin)
    check(receipt['parent'] == encoding.SOURCE and receipt['stage'] == 'L2.64b-answer-encoding', 'Encoding')
    check(digest(Path(encoding.__file__)) == receipt['code']['l2_antique_encode.py'], 'Encoder changed')
    roles = json.loads((home / 'roles.json').read_text())
    return home, base, pin, roles


def load(base, role, n):
    ticks = encoding.bounds(n)
    parts = []
    for a, b in zip(ticks[:-1], ticks[1:], strict=True):
        start, x, mean, lengths = encoding.read_shard(base / f'{role}-{a:06d}.npz')
        check(start == a and b == start + len(lengths), 'Boundaries')
        encoding.validate(x, mean, lengths, role)
        parts.append((x, mean, lengths))
    matrix_parts, states, sizes = zip(*parts, strict=True)
    return sparse.vstack(matrix_parts, format='csr'), np.vstack(states), np.concatenate(sizes)


def judged(home, docs, roles, key):
    check(key in ('fit', 'readout'), 'Unknown split')
    ids = roles['sets'][key]
    selected = set(ids)
    take = {k: i for i, k in enumerate(docs)}
    groups = {i: [] for i in ids}
    allowed = {i: set(keys) for i, keys in roles['keep'].items()}
    with (home / LABEL).open() as f:
        for line in f:
            i, _, doc, grade = line.split()
            if i not in selected or (key == 'fit' and doc not in allowed.get(i, ())):
                continue
            groups[i].append((take[doc], int(grade)))
    return [sorted(groups[i]) for i in ids]


def scale(q, d, n):
    transpose = d.T.tocsr().astype(float)
    power = 0.
    for i in range(0, n, 16):
        s = (q[i:min(n, i + 16)].astype(float) @ transpose).toarray()
        power += np.square(np.partition(s, -10, axis=1)[:, -10:]).sum()
    check(power > 0., 'Channel')
    return float(np.sqrt(power / (10 * n)))


def labeled_scores(q, d, owner, take):
    x = q[owner].astype(float).multiply(d[take])
    return x.sum(1).A1


def learn(q, d, lq, ld, alpha, mean, lengths, labels):
    sample = [(i, k, grade) for i, group in enumerate(labels) for k, grade in group]
    owner, take, y = np.array(sample, dtype=np.int64).T
    check(len(sample) == 16263 and len(set(take)) == len(sample), 'Retained edges')
    s = labeled_scores(q, d, owner, take) + alpha * labeled_scores(lq, ld, owner, take)
    stats = statistics(mean, lengths, take)
    x = features(mean[take], lengths[take], stats)
    weights, info = {}, {}
    for name in HEADS:
        weights[name], info[name] = fit(x, s, y, owner, name)
        check(info[name]['strict'] == 91074, 'Fit set')
        info[name]['clipped'] = 0
        print('Frozen', name, info[name]['steps'], flush=True)
    factors = np.empty((len(HEADS), len(lengths)))
    for i in range(0, len(lengths), 4096):
        sl = slice(i, i + 4096)
        block = features(mean[sl], lengths[sl], stats)
        for j, name in enumerate(HEADS):
            factors[j, sl], n = multipliers(block, weights[name])
            info[name]['clipped'] += n
    check(np.isfinite(factors).all(), 'Scaling')
    for k, row in zip(HEADS, factors, strict=True):
        info[k]['factor'] = np.quantile(row, [0., .05, .5, .95, 1.]).tolist()
    return dict(**stats, **weights, factors=factors), info


def experiment(out):
    home, base, pin, roles = source()
    docs, queries = texts(home / DOC), texts(home / QUERY)
    order = roles['sets']['fit'] + roles['sets']['readout']
    labels = judged(home, docs, roles, 'fit')
    check(len(labels) == 1455, 'Training only')
    q, _, _ = load(base, 'query', len(order))
    d, mean, lengths = load(base, 'document', len(docs))
    print('Verified shards', d.shape, flush=True)
    lq, ld = bm25([queries[k] for k in order], list(docs.values()))
    files = {k: matrix(out / k, v) for k, v in [('lq.npz', lq), ('ld.npz', ld)]}
    print('BM25', ld.shape, ld.nnz, flush=True)
    n = len(labels)
    a, b = scale(q, d, n), scale(lq, ld, n)
    alpha = .1 * a / b
    print('Frozen alpha', alpha, flush=True)
    arrays, info = learn(q, d, lq, ld, alpha, mean, lengths, labels)
    path = out / 'priors.npz'
    with path.open('xb') as f:
        np.savez(f, **arrays)
    files[path.name] = digest(path)
    return dict(parent=pin, files=files, fits=info, rms=[a, b],
                summary=dict(questions=n, alpha=alpha, semantic=d.nnz, lexical=ld.nnz))


if __name__ == '__main__':
    run('L2.64c-answer-prior', experiment)
