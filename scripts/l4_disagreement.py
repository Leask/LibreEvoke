"""Partial identification, missing positives and a private TRAIN-only judge packet."""

from collections import Counter, defaultdict
from pathlib import Path
import sys

import numpy as np

from l4_kp_encode import parent
from l4_kp_eval import collection, frozen, live, measure
from l4_run import ROOT, check, save, sha, verify
from l4_score import encoded


BANK = 'f59c66b67cf379a7296b0d52d4b7803a38ec180ac282384c281817dec1456062'
QUERIES = '608e23df2184123bd392ba7618e0f8dfed32bd7505fa722577d7e36c04dded98'
REFERENCE = '5c3bcd14fda142c981ae3de7d3fb5637bf7b916a72169ee32aef32efcf042c07'
ROUTES = ('bm25', 'sae', 'F', 'dense')
SEED = 45001


def bounds(rank_a, rank_b, pos, unknown, cutoff, discounted):
    """Exact signed gap for all completions of the supplied unknown set."""
    n = len(rank_a)
    check(0 < cutoff <= n and pos and not set(pos).intersection(unknown),
          'Invalid labels')
    w = np.zeros(n)
    w[:cutoff] = 1 / np.log2(2 + np.arange(cutoff)) if discounted else 1.
    delta = w[rank_a] - w[rank_b]
    given = delta[pos].sum()
    # At exactly j extra positives, both rankings have the same denominator.
    choices = np.sort(delta[unknown])
    counts = len(pos) + np.arange(len(choices) + 1)
    denom = w.cumsum()[counts - 1] if discounted else counts
    lower = (given + np.r_[0., choices.cumsum()]) / denom
    upper = (given + np.r_[0., choices[::-1].cumsum()]) / denom
    return [lower.min(), lower[0], upper.max()]


def rank_map(orders, shape):
    check(set(orders) == set(ROUTES), 'Missing route')
    for order in orders.values():
        check(order.shape == shape and np.issubdtype(order.dtype, np.integer)
              and np.all(np.sort(order, axis=1) == np.arange(shape[1])), 'Order')
    return {k: a.argsort(axis=1) for k, a in orders.items()}


def judgments(row, docs):
    known = row['positive'] + row['negative']
    check(row['positive'] and len(known) == len(set(known))
          and min(known) >= 0 and max(known) < len(docs), 'Conflicting labels')
    unknown = np.ones(len(docs), dtype=bool)
    unknown[known] = False
    same = np.array([(d['topic'], d['side']) == (row['topic'], row['side'])
                     for d in docs])
    check(same[known].all(), 'Invalid scope')
    return np.flatnonzero(unknown), np.flatnonzero(unknown & same)


def packet(rows, docs, ranks):
    rng = np.random.default_rng(SEED)
    samples = []
    population = Counter()
    for i, row in enumerate(rows):
        unjudged, _ = judgments(row, docs)
        pools = defaultdict(list)
        for j in unjudged:
            routes = [k for k in ROUTES if ranks[k][i, j] < 10]
            if len(routes) == 1:
                group = routes[0] + '_only'
            else:
                group = 'shared' if routes else 'background'
            pools[group].append(int(j))
        pools['miss'] = [j for j in row['positive'] if ranks['F'][i, j] >= 100]
        pools['low'] = row['negative']
        for group in sorted(pools):
            options = pools[group]
            if not options:
                continue
            population[group] += len(options)
            j = int(rng.choice(options))
            samples.append(dict(i=i, j=j, group=group, population=len(options),
                                probability=1 / len(options),
                                ranks={k: int(ranks[k][i, j]) + 1 for k in ROUTES}))
    blind, key = [], {}
    for idx in rng.permutation(len(samples)):
        meta = samples[idx]
        token = rng.bytes(16).hex()
        check(token not in key, 'Duplicate token')
        key[token] = meta
        blind.append(dict(code=token, query=rows[meta['i']]['query'],
                          document=docs[meta['j']]['text'], label=None, evidence=None))
    return blind, key, dict(population=population, drawn=Counter(m['group'] for m in samples))


def missing(rows, q, d, ranks):
    total = Counter()
    for i, r in enumerate(rows):
        a = live(q, i)
        aw = live(q, i, True)
        rivals = [live(d, j) for j in r['negative'] if ranks['F'][i, j] < 10]
        misses = [j for j in r['positive'] if ranks['F'][i, j] >= 100]
        total['queries_with_misses'] += bool(misses)
        for j in misses:
            x = live(d, j)
            xw = live(d, j, True)
            total['misses'] += 1
            for label, left, right in [('native', a, x), ('widen_q', aw, x),
                                       ('widen_d', a, xw), ('widen_both', aw, xw)]:
                total[label] += bool(left.keys() & right.keys())
            recovered = [k for k in ROUTES if ranks[k][i, j] < 100]
            for k in recovered:
                total[k] += 1
            total['any_route'] += bool(recovered)
            total['dense_only'] += recovered == ['dense']
            total['dense_no_native'] += 'dense' in recovered and not a.keys() & x.keys()
            if not rivals:
                continue
            total['with_low'] += 1
            total['pairs'] += len(rivals)
            exclusive = a.keys() & x.keys()
            total['exclusive_over_all'] += bool(exclusive.difference(*rivals))
            dominated = [all(x.get(k, 0.) <= y.get(k, 0.) for k in a) for y in rivals]
            total['dominated_pairs'] += sum(dominated)
            total['dominated_by_any'] += any(dominated)
    return dict(total)


def audit(rows, docs, ranks):
    table = defaultdict(list)
    coverage = Counter()
    for i, row in enumerate(rows):
        a, b = ranks['F'][i], ranks['dense'][i]
        unknown, narrow = judgments(row, docs)
        for k in ROUTES:
            rank = ranks[k][i]
            coverage[k + '_top_unknown'] += int((rank[unknown] < 10).sum())
            coverage[k + '_top_narrow'] += int((rank[narrow] < 10).sum())
        for metric, cutoff, discounted in [('n10', 10, True), ('r100', 100, False)]:
            for scope, ids in [('all', unknown), ('same', narrow)]:
                table[metric + '_' + scope].append(
                    bounds(a, b, row['positive'], ids, cutoff, discounted))
    result = {}
    for k, values in table.items():
        x = np.array(values)
        result[k] = dict(interval=x.mean(0).tolist(),
                         forced_win=int((x[:, 0] > 1e-12).sum()),
                         forced_loss=int((x[:, 2] < -1e-12).sum()),
                         both_signs=int(((x[:, 0] < -1e-12) & (x[:, 2] > 1e-12)).sum()))
    return dict(bounds=result, coverage=coverage)


def main(out, name, pin):
    dense = verify(ROOT / 'runs' / name, pin)
    check(sha(dense.parent / 'src/l4_disagreement_dense.py') ==
          sha(Path(__file__).with_name('l4_disagreement_dense.py')), 'Dense producer')
    old = verify(ROOT / 'runs/i05', REFERENCE)
    bank, *_ = parent('g04', BANK, 'bank')
    queries, *_ = parent('g05', QUERIES, 'allq')
    docs, panel, *_ = collection(True)
    keep = [i for i, r in enumerate(panel) if not r['dev']]
    rows = [panel[i] for i in keep]
    check(len(keep) == 137 and len(docs) == 5583, 'Cohort')
    y = encoded(queries, 'query', [r['query'] for r in panel])
    q = {k: v[keep] for k, v in y.items()}
    d = encoded(bank, 'document', [r['text'] for r in docs])
    scores, *_ = frozen(docs, rows, q, d)
    orders = {k: np.argsort(-v, axis=1, kind='stable') for k, v in scores.items()}
    orders['dense'] = np.load(dense / 'order.npy', allow_pickle=False)
    ranks = rank_map(orders, (len(keep), len(docs)))
    with np.load(old / 'metrics.npz', allow_pickle=False) as ref:
        for k in ROUTES:
            check(np.array_equal(measure(-ranks[k], rows), ref[k]), 'Ranking drift')
    result = audit(rows, docs, ranks)
    result['missing'] = missing(rows, q, d, ranks)
    blind, key, result['sample'] = packet(rows, docs, ranks)
    save(out / 'review.json', blind)
    save(out / 'private.json', key)
    save(out / 'summary.json', result)


if __name__ == '__main__':
    main(Path(sys.argv[1]), *sys.argv[2:])
