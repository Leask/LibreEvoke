"""One-shot full collection retrieval after every training head is sealed."""

import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
import l2_answer_fit as training
from l2_answer_metrics import NAMES, metrics, reference, summarize
import l2_answer_prior as prior
from l2_antique import DOC, LABEL, texts
from l2_fiqa_run import ROOT, parent, run


def evaluation(home, docs, roles):
    names = roles['sets']['readout']
    known = training.judged(home, docs, roles, 'readout')
    keys = set(names)
    take = {k: i for i, k in enumerate(docs)}
    chosen = set()
    with (home / LABEL).open() as f:
        for line in f:
            i, origin, doc, grade = line.split()
            if i in keys and origin == 'U0':
                check(grade == '4', 'Chosen answer')
                chosen.add((i, take[doc]))
    result = []
    for i, group in zip(names, known, strict=True):
        idx, grades = np.asarray(group, dtype=int).T
        mask = np.array([(i, k) in chosen for k in idx])
        result.append((idx, grades, mask))
    check(len(result) == len(keys) == 485, 'Readout queries')
    return result


def restore():
    home, base, pin, roles = training.source()
    key = 'j6403'
    record = json.loads((ROOT / 'results' / key / 'done.json').read_text())['receipt']
    folder, r = parent(key, record)
    check(r['stage'] == 'L2.64c-answer-prior' and r['parent'] == pin, 'Parent encoding')
    for mod in (prior, training):
        path = Path(mod.__file__)
        check(digest(path) == r['code'][path.name], 'Source drift')
    q, _, _ = training.load(base, 'query', 1940)
    d, mean, sizes = training.load(base, 'document', 403666)
    with np.load(folder / 'priors.npz', allow_pickle=False) as z:
        stats = dict(z)
    factors = stats.pop('factors')
    check(factors.shape == (len(prior.HEADS), d.shape[0]), 'Factor shape')
    for i in range(0, d.shape[0], 4096):
        sl = slice(i, i + 4096)
        block = prior.features(mean[sl], sizes[sl], stats)
        for j, name in enumerate(prior.HEADS):
            recalculated, _ = prior.multipliers(block, stats[name])
            np.testing.assert_array_equal(factors[j, sl], recalculated)
    lq, ld = [sparse.load_npz(folder / f'{k}.npz') for k in ('lq', 'ld')]
    n = r['summary']['questions']
    check(n == 1455 and ld.shape[0] == d.shape[0] and q.shape[0] == lq.shape[0], 'Layout')
    print('Factors replayed', factors.shape, flush=True)
    gold = evaluation(home, texts(home / DOC), roles)
    return q[n:], d, lq[n:], ld, r['summary']['alpha'], factors, gold, record


def stats(channels):
    visits = 0
    postings = 0
    offsets = 1
    for q, d in channels:
        df = np.bincount(d.indices, minlength=d.shape[1])
        visits = visits + np.asarray(q.astype(bool).astype(np.int64) @ df).ravel()
        postings += int(d.nnz)
        offsets += d.shape[1]
    return dict(postings=postings, payload_bytes=postings * 6 + offsets * 4,
                mean=float(visits.mean()), p95=float(np.percentile(visits, 95))), visits


def apply(d, factors):
    if factors is None:
        return d, 0
    v, underflow = prior.rescale(d, factors)
    check(np.array_equal(d.indptr, v.indptr) and np.array_equal(d.indices, v.indices), 'Support')
    return v, underflow


def evaluate(name, q, d, lq, ld, alpha, factors, gold):
    arm = 'Relative' if name == 'ThinRelative' else name
    coeff = factors[prior.HEADS.index(arm)] if arm in prior.HEADS else None
    channels = []
    count = 0
    if name != 'Lexical':
        semantic, hits = apply(d, coeff)
        count += hits
        channels.append((q.astype(float), semantic))
    if name != 'Semantic':
        lexical, hits = apply(ld, coeff)
        count += hits
        channels.append((alpha * lq.astype(float), lexical))
    cost, visits = stats(channels)
    rows = []
    transpose = [(u, v.T.tocsr().astype(float)) for u, v in channels]
    for start in range(0, len(gold), 16):
        block = slice(start, start + 16)
        scores = sum((u[block] @ t).toarray() for u, t in transpose)
        for j, row in enumerate(scores):
            i = start + j
            entry = metrics(row, *gold[i])
            if i < 32:
                np.testing.assert_allclose(entry, reference(row, *gold[i]), rtol=1.e-11, atol=1.e-12)
            rows.append(entry)
    return np.stack(rows), cost, visits, count


def experiment(out):
    q, d, lq, ld, alpha, factors, gold, record = restore()
    table, cost, visits, underflow, times = {}, {}, {}, {}, {}
    thin = cut(d, 96)
    for name in NAMES:
        start = time.monotonic()
        base = thin if name.startswith('Thin') else d
        entry = evaluate(name, q, base, lq, ld, alpha, factors, gold)
        table[name], cost[name], visits[name], underflow[name] = entry
        times[name] = time.monotonic() - start
        print('Scored', name, len(table[name]), 'seconds', round(times[name], 1), flush=True)
    for arm in prior.HEADS:
        np.testing.assert_array_equal(visits[arm], visits['Hybrid'])
    np.testing.assert_array_equal(visits['Thin'], visits['ThinRelative'])
    report = summarize(table, cost)
    path = out / 'readout.npz'
    with path.open('xb') as f:
        np.savez(f, **table, **{'visits_' + k: v for k, v in visits.items()})
    return dict(parent=record, files={path.name: digest(path)}, seconds_by_arm=times,
                underflow=underflow, labels=sum(len(g[0]) for g in gold),
                selected=sum(int(g[2].sum()) for g in gold), **report)


if __name__ == '__main__':
    run('L2.64d-retrieval', experiment)
