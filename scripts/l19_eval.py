"""Single-pass, full-catalog retrieval with independently encoded postings."""

from contextlib import chdir
import time

import numpy as np
import torch

from l1_encode import bind, check, digest
from l11_metrics import work
from l12_witness import idle, source
from l13_eval import bootstrap
from l13_scores import SEEDS
from l14_data import bounds, grades, inputs
from l15_scale import verify_trace
from l15_slates import DATA, LEGACY, OLD, OUT, receipt
from l19_head import ARMS, STATES, bank, bm25, emit, network, truncate
from l19_train import config

DISCOUNT = 1. / np.log2(np.arange(2, 12))


def labels(name):
    if name == 'esci':
        with chdir(OLD):
            db = inputs()
            selected = list(bounds('eval'))
            rows = grades(db, 'eval')
            return selected, [dict(zip(db['docs'][i], y, strict=True))
                              for i, y in zip(selected, rows, strict=True)]
    with chdir(LEGACY):
        queries = source('wands')['query']
        return list(range(len(queries))), [r['grades'] for r in queries]


def top(scores, k=100):
    """Descending score, ascending catalog ID, including boundary ties."""
    out = np.empty((len(scores), k), dtype='i')
    for i, row in enumerate(scores):
        floor = np.partition(row, len(row) - k)[-k]
        high = np.flatnonzero(row > floor)
        ids = np.r_[high, np.flatnonzero(row == floor)[:k - len(high)]]
        out[i] = ids[np.lexsort((ids, -row[ids]))]
    return out


def rank(q, d, lexical):
    dt = d.T.tocsr()
    raw, mixed = [], []
    for a in range(0, q.shape[0], 64):
        take = slice(a, a + 64)
        s = (q[take] @ dt).toarray()
        raw.append(top(s))
        mixed.append(top(s + lexical[take]))
    return np.vstack(raw), np.vstack(mixed)


def assess(order, rows, ideal):
    graded = np.array([[y.get(j, 0.) for j in ids] for y, ids in zip(rows, order, strict=True)])
    total = np.array([sum(v > 0 for v in y.values()) for y in rows])
    ndcg = (graded[:, :10] @ DISCOUNT) / np.where(ideal > 0, ideal, 1.)
    recall = (graded > 0).sum(1) / np.maximum(1, total)
    hits = (graded[:, :10] > 0).sum(1) / np.maximum(1, total)
    judged = np.array([sum(j in y for j in ids[:10]) / 10.
                        for y, ids in zip(rows, order, strict=True)])
    return np.column_stack([ndcg, recall, hits, judged])


def summary(name, ideal, scores):
    use = ideal > 0
    ds = dict(keys=np.arange(len(use)), domains=np.repeat(name, len(use)), ideal=ideal)
    groups = dict(base=['base'], base32=['base32'])
    for k in (*ARMS, 'R32'):
        groups[k] = [f'{k}-{s}' for s in SEEDS]
    values = {k: np.mean([scores[key] for key in keys], axis=0) for k, keys in groups.items()}
    means = {k: v[use].mean(0).tolist() for k, v in values.items()}
    checks = {}
    for k, b in [('R', m) for m in ('base', 'H', 'T', 'N', 'A')] + [('R32', 'base32')]:
        diff = values[k] - values[b]
        checks[k + '-' + b] = dict(delta=diff[use].mean(0).tolist(), ci=bootstrap(ds, diff[:, 0]))
    seeds = {k: (v - values['base32' if k.startswith('R32-') else 'base'])[use].mean(0).tolist()
             for k, v in scores.items() if '-' in k}
    return dict(means=means, contrasts=checks, seeds=seeds)


def describe(x):
    return [float(x.mean()), float(np.percentile(x, 95))]


def same(x, y):
    return (x.shape == y.shape and np.array_equal(x.indptr, y.indptr) and
            np.array_equal(x.indices, y.indices))


def encode_side(name, role, models):
    store = bank(name, role)
    result = emit(store, role, models, 'cuda')
    check(all(same(store[0], x) for x in result.values()), 'Support drift')
    return dict(base=store[0], **result)


def panel(name, models, alpha):
    start = time.monotonic()
    selected, rows = labels(name)
    ideal = np.array([sum(v * w for v, w in zip(sorted(y.values(), reverse=True), DISCOUNT))
                      for y in rows])
    lq, ld = bm25(name, selected)
    lex_work = work(lq, ld)
    lexical = (lq @ ld.T).toarray()
    lexical *= alpha
    qs = encode_side(name, 'query', models)
    queries = {k: x[selected] for k, x in qs.items()}
    docs = encode_side(name, 'document', models)
    ref = queries['base']
    ref32 = truncate(ref)
    d = docs['base']
    check(lexical.shape == (ref.shape[0], d.shape[0]), 'Catalog shape')
    native = work(ref, d)
    print(name, len(rows), d.shape, int((ideal > 0).sum()), 'ready')
    ranks, visits = {}, {}
    sets = dict(raw={}, hybrid={})
    for k, q in queries.items():
        check(np.array_equal(work(q, docs[k]), native), 'Nominal visits changed')
        variants = [(k, q)]
        if k == 'base' or k.startswith('R-'):
            variants.append((k.replace('base', 'base32').replace('R-', 'R32-'), truncate(q)))
        for key, query in variants:
            raw, hybrid = rank(query, docs[k], lexical)
            for mode, order in [('raw', raw), ('hybrid', hybrid)]:
                ranks[key + '_' + mode] = order
                sets[mode][key] = assess(order, rows, ideal)
            if key.startswith(('R32-', 'base32')):
                count = work(query, docs[k])
                overlap = query.astype(bool).multiply(ref32.astype(bool)).nnz
                visits[key] = dict(raw=describe(count), total=describe(count + lex_work),
                                   retained=overlap / ref32.nnz)
            print(name, key, round(float(sets['hybrid'][key][ideal > 0, 0].mean()), 6),
                  round(time.monotonic() - start, 2))
    path = DATA / (name + '-ranks.npz')
    check(not path.exists(), 'Existing ranking')
    np.savez_compressed(path, **ranks)
    result = {k: summary(name, ideal, v) for k, v in sets.items()}
    return dict(queries=len(rows), valid=int((ideal > 0).sum()), documents=d.shape[0],
                query_nnz=ref.nnz, doc_nnz=d.nnz, lexical_nnz=ld.nnz, sha=digest(path),
                work=dict(raw=describe(native), lexical=describe(lex_work),
                          total=describe(native + lex_work), small=visits),
                seconds=time.monotonic() - start, **result)


def gates(panels, equal):
    p = panels['esci']['hybrid']
    diff = p['contrasts']['R-base']
    return dict(gain=diff['delta'][0] >= .003, ci=diff['ci'][0] > 0,
                seeds=all(p['seeds'][f'R-{s}'][0] > 0 for s in SEEDS),
                controls=all(p['contrasts']['R-' + k]['delta'][0] > 0 for k in 'HTNA'),
                recall=diff['delta'][1] >= -.002, support=equal,
                transfer=panels['wands']['hybrid']['contrasts']['R-base']['delta'][0] >= 0.)


def main():
    torch.set_num_threads(1)
    lock = receipt('lock')
    check(lock['config'] == config(), 'Configuration changed')
    trace = verify_trace(lock)
    equal = all(r['equal'] for r in receipt('esci')['files'].values())
    print('Reference match:', equal, 'trace:', trace['n'])
    check(set(lock['states']) == {f'{a}-{s}' for a in ARMS for s in SEEDS}, 'Missing states')
    idle()
    models = {}
    for k, sha in lock['states'].items():
        path = STATES / (k + '.pt')
        check(digest(path) == sha, k)
        model = network()
        model.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
        models[k] = model.eval().cuda()
    panels = {}
    for name in ('esci', 'wands'):
        panels[name] = panel(name, models, lock['stats']['alpha'])
        bind(OUT / (name + '-report.json'), panels[name])
    checks = gates(panels, equal)
    bind(OUT / 'audit.json', dict(panels=panels, trace=trace, checks=checks,
                                  promote=all(checks.values()), lock=digest(OUT / 'lock.json'),
                                  wands=digest(OUT / 'wands.json')))
    print(checks)


if __name__ == '__main__':
    main()
