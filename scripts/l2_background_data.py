"""FIQA TRAIN feature, control and offline teacher assembly for L2.44."""

import numpy as np
from scipy import sparse

from l1_encode import check
from l2_background import pad, shuffle_tokens
from l2_fit_tokens import WORDS, locations
from l2_fiqa_run import parent
from l2_frontier import ROUTE
from l2_frontier_teacher import POOL
from l2_keepprice import feature_set, select
from l2_keepprice_run import MARGINAL
from l2_marginal import metric
from l2_marginal_run import SOURCE, inputs


def key_features(items, q, lq, a, context, size):
    # No positions from the background corpus or relevance labels enter the head.
    selected = [select(t, 'SemanticCap')[:t[3]] for t in items]
    counts = np.array([int(x.sum()) for x in selected])
    widths = counts + np.diff(lq.indptr)
    check(counts.min() > 0, 'Silent anchor')
    shape = (len(items), widths.max())
    base = np.zeros(shape, dtype=np.float64)
    columns = np.full(shape, size, dtype=np.int64)
    vocabulary = q.shape[1]
    stats = np.zeros((*shape, 15), dtype=np.float32)
    indices = np.zeros(shape, dtype=np.int64)
    at, words_start = context
    for row, (item, take) in enumerate(zip(items, selected, strict=True)):
        left = slice(q.indptr[row], q.indptr[row + 1])
        right = slice(lq.indptr[row], lq.indptr[row + 1])
        n, width = counts[row], widths[row]
        stats[row, :n] = item[0][:item[3]][take]
        stats[row, n:width] = item[0][item[3]:]
        indices[row, :n] = at[left][take]
        indices[row, n:width] = words_start + np.arange(right.start, right.stop)
        columns[row, :n] = q.indices[left][take]
        columns[row, n:width] = vocabulary + lq.indices[right]
        base[row, :n] = q.data[left][take]
        base[row, n:width] = a * lq.data[right].astype(float)
    check(np.array_equal(columns < size, base > 0) and np.isfinite(stats).all(), 'Active keys')
    semantic = columns < vocabulary
    shuffled = shuffle_tokens(indices, base > 0, semantic)
    return dict(semantic=semantic, active=base > 0, base=base, stats=stats, cols=columns,
                order=indices, shuffled=shuffled)


def context(folder, ids, win, lq):
    root, _ = parent('k4002', WORDS)
    with np.load(root / 'context.npz', allow_pickle=False) as z:
        check(np.array_equal(ids, z['ids']) and np.array_equal(z['indptr'], lq.indptr)
              and np.array_equal(z['words'], lq.indices), 'Word features')
        words = z['features']
    with np.load(folder / 'tokens.npz', allow_pickle=False) as z:
        check(np.array_equal(ids, z['ids']), 'Token rows')
        tokens = z['tokens']
        offsets = z['offsets']
    check(offsets[-1] == len(tokens), 'Length')
    values = np.vstack([tokens, words]).astype(np.float32)
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    check(np.isfinite(values).all() and np.min(norms) > 0., 'Context')
    return (locations(win, offsets), len(tokens)), values / norms * np.float32(np.sqrt(768.))


def matrix(cols, weights, width):
    alive = cols < width
    rows, _ = np.nonzero(alive)
    x = sparse.csr_matrix((weights[alive].astype(float), (rows, cols[alive])), shape=(len(cols), width))
    check(x.nnz == alive.sum() and (x.data > 0).all(), 'Lost support')
    return x


def grade(q, d, positives):
    rows = []
    for lo in range(0, len(positives), 32):
        scores = (q[lo:lo + 32].astype(float) @ d.T).toarray()
        rows.extend(metric(v, positives[lo + j])[0, :2] for j, v in enumerate(scores))
    check(len(rows) == len(positives), 'Score count')
    return np.array(rows)


def controls(ids, d, q, full, lq, ld, a, keys, gold):
    root, b = parent('b4101', ROUTE)
    check(b['source'] == SOURCE and b['marginal'] == MARGINAL, 'Route')
    base = keys['base']
    cols = keys['cols']
    sem = keys['semantic']
    all_doc = sparse.hstack([d, ld], format='csr')
    all_doc.sort_indices()
    results = {}
    with np.load(root / 'fit.npz', allow_pickle=False) as z:
        check(np.array_equal(z['ids'], ids), 'Control IDs')
        results['Q64'] = grade(q, d, gold)
        anchor = matrix(cols, base, d.shape[1])
        results['Anchor'] = grade(anchor, d, gold)
        all_query = matrix(cols, base, all_doc.shape[1])
        results['All'] = grade(all_query, all_doc, gold)
        for label, name in [('Q64', 'Complete'), ('All', 'All'), ('Anchor', 'None')]:
            np.testing.assert_allclose(results[label], z[name], atol=1.e-12, rtol=0.)
    initial = matrix(cols, np.where(sem, base, .5 * base), all_doc.shape[1])
    results['Initial'] = grade(initial, all_doc, gold)
    hybrid = sparse.hstack([q.astype(float), lq.astype(float) * a], format='csr')
    wide = sparse.hstack([full, ld], format='csc')
    results['Full'] = grade(hybrid, wide, gold)
    visits = np.diff(all_doc.tocsc().indptr)
    work = np.add.reduceat(visits[all_query.indices].astype(np.int64), all_query.indptr[:-1])
    for k, v in [('mean', work.mean()), ('p95', np.percentile(work, 95))]:
        check(abs(v - b['work']['All'][k]) < 1.e-6, 'Work drift')
    return results, all_doc, work


def frontier(ids, components, teacher):
    directory, receipt = parent('f4201', POOL)
    check(receipt['source'] == SOURCE and receipt['summary']['passed'], 'Pool')
    with np.load(directory / 'pool.npz', allow_pickle=False) as z:
        check(np.array_equal(ids, z['ids']) and np.array_equal(components, z['components']), 'Pool IDs')
        docs = z['docs']
        starts = np.r_[0, np.cumsum(z['lengths'])]
        pool, mask = pad(np.split(docs, starts[1:-1]))
    result = dict(frontier=pool, mask=mask)
    if teacher is not None:
        root, t = parent('t4201', teacher)
        check(t['pool'] == POOL and t['summary']['passed'], 'Teacher gate')
        blocks = []
        for lo in range(0, len(ids), 32):
            end = min(lo + 32, len(ids))
            with np.load(root / f'logits-{lo:04d}.npz', allow_pickle=False) as z:
                check(np.array_equal(z['ids'], ids[lo:end])
                      and np.array_equal(z['docs'], docs[starts[lo]:starts[end]]), 'Teacher rows')
                blocks.append(z['logits'])
        both = np.vstack(blocks)
        check(np.isfinite(both).all() and both.shape == (mask.sum(), 2), 'Logits')
        for k, name in enumerate(('Distilled', 'Blank')):
            x = np.zeros(pool.shape, dtype=np.float32)
            x[mask] = both[:, k]
            result[name] = x
    return result


def assemble(alignment, teacher):
    folder, r = parent('a4401', alignment)
    _, m = parent('m3901', MARGINAL)
    check(r['source'] == m['source'] == SOURCE and r['words'] == WORDS, 'Source')
    alpha = m['alpha']
    q, full, d, lq, ld, win, roles, ids, _ = inputs()
    items = feature_set(q, d, lq, ld, win, alpha, ids)
    q, lq, win = q[ids], lq[ids], win[ids]
    gold = [roles['positives'][i] for i in ids]
    components = np.take(roles['component'], ids)
    groups, mapping = np.unique(components, return_inverse=True)
    check(len(groups) == 3095 and len(ids) == 3096, 'Partition')
    pointers, hidden = context(folder, ids, win, lq)
    keys = key_features(items, q, lq, alpha, pointers, d.shape[1] + ld.shape[1])
    metrics, docs, work = controls(ids, d, q, full, lq, ld, alpha, keys, gold)
    targets, valid = pad(gold)
    keys.update(frontier(ids, components, teacher))
    keys.update(gold=targets, valid=valid, hidden=hidden)
    return keys, docs, gold, metrics, ids, components, mapping % 5, work
