"""Exploratory endpoint swaps on L2.11c, not training or model selection."""

import json

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_angle_parent import DENSE
from l2_bank_eval import lexical, score
from l2_exposure import postings
from l2_metrics import describe
from l2_probe_run import BUDGET, parent, read
from l2_rotation import evaluate_one
from l2_transfer_eval import targets
from l2_transfer_run import CELLS, source, START
import l2_screen as base

PARENTS = {
    'u1101': '629f1587dd4bc85481f77b35a1ed82119f322ee9f0a92cec0462de1e689e2383',
    'vu1101': '3d0b5503384cc233cd9f3fd6b6498c5de91c306c94d7a39a86efdf5c92526f1a',
}


def effects(baseline, query, document, both):
    """Split each scalar effect equally over the two replacement orders."""
    return dict(query=float((query - baseline + both - document) / 2),
                document=float((document - baseline + both - query) / 2),
                joint=float(both - baseline), interaction=float(both - query - document + baseline))


def load(name):
    root = base.ROOT / 'results' / name
    rc = read(root / 'receipt.json')
    check(not (root / 'failure.json').exists()
          and read(root / 'done.json')['receipt'] == digest(root / 'receipt.json') == PARENTS[name],
          'Incomplete run')
    for k, sha in rc['code'].items():
        check(digest(base.CODE / k) == sha, 'Source changed: ' + k)
    return root, rc


def run():
    path, codes = load('u1101')
    out, ref = load('vu1101')
    sha, _, qs, docs, sizes, y, first, q0, d0 = source()
    check(sha == codes['budget'] and ref['parent'] == PARENTS['u1101']
          and digest(out / 'scores.npz') == ref['scores'], 'Ancestry')
    with np.load(out / 'scores.npz', allow_pickle=False) as values:
        data = dict(values)
    sizes, y = sizes[START:], y[first:]
    check(np.array_equal(sizes, data['sizes']) and np.array_equal(y, data['labels']), 'Panel')
    scale = read(DENSE / 'receipt.json')['calibration']['dense']
    order = targets(data['teacher'] / scale, y, sizes)
    cuts = sizes.cumsum()[:-1]
    grade = np.split(y, cuts)
    c = parent()[1]['calibration']
    lq, ld = lexical(docs, qs[START:], docs[first:])
    lx = (lq @ ld.tocsc().T).toarray() * c['alpha'] / c['scale']['lexical']
    offset = np.load(BUDGET / 'jp-lexical.npy', allow_pickle=False)[first:len(docs)]
    lex = c['alpha'] * offset / c['scale']['lexical']
    lex_work = postings(lq, ld)
    hot = d0.getnnz(axis=0) >= .1 * d0.shape[0]

    def measure(q, d, name=None):
        sem, summary = describe(q, d, sizes)
        work = postings(q, d)
        z = sem.astype(float) / c['scale']['matched'] + lex
        matrix = (q @ d.tocsc().T).toarray().astype(float)
        matrix /= c['scale']['matched']
        matrix += lx
        stats, _ = score(matrix, z, y, sizes)
        votes = [evaluate_one(x, x, t, g)[0] for x, t, g in
                 zip(np.split(z, cuts), order, grade, strict=True)]
        df = d.getnnz(axis=0)
        active = q.getnnz(axis=0)
        check(summary['visits'] == work.mean() and int(work.sum()) == int(active @ df), 'Work')
        combined = work + lex_work
        result = {k: stats[k] for k in ('ndcg', 'strict', 'known_e_100')}
        result.update(agreement=float(np.mean(votes)), mean=float(combined.mean()),
                      p95=float(np.percentile(combined, 95)),
                      high=float(active[hot] @ df[hot] / q.shape[0]))
        if name:
            check(np.array_equal(z, data[name]), 'Changed slate scores')
            expected = dict(**ref['stats'][name], **ref['work'][name])
            check(all(abs(v - expected[k]) < 1.e-10 for k, v in result.items() if k != 'high'),
                  'Endpoint drift')
        return result

    def get(name):
        p = path / (name + '.npz')
        check(digest(p) == codes['files'][p.name], 'Changed postings')
        return sparse.load_npz(p)

    zero = measure(q0, d0, 'zero')
    table = {}
    for key in CELLS:
        q1, d1 = get(key + '-q'), get(key + '-d')
        q = measure(q1, d0)
        d = measure(q0, d1)
        both = measure(q1, d1, key)
        attribution = {k: effects(zero[k], q[k], d[k], both[k]) for k in zero}
        table[key] = dict(query=q, document=d, both=both, effects=attribution)
    return dict(parents=PARENTS, zero=zero, table=table,
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


if __name__ == '__main__':
    print(json.dumps(run(), allow_nan=False))
