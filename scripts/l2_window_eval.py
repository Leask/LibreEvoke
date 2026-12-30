"""Apply only the opposite source's frozen head before the first posting read."""

import resource

import numpy as np

from l1_encode import check
from l2_fiqa_run import run
from l2_teacher_panel import chunk, offline
from l2_window import CENTERS, NAMES, SEED, features, predict, utility
from l2_window_run import SOURCES, STAGE, TRAINING, corpus, explicit, restore

FIT = 'w7203'
REFS = (*NAMES[1:], 'Full', 'Semantic', 'Lexical')


def encode(q, centers, mode):
    v = q.astype(float)
    word = v.indices >= 32768
    if mode in ('Semantic', 'Lexical'):
        v.data[word if mode == 'Semantic' else ~word] = 0.
        v.eliminate_zeros()
    elif mode in NAMES:
        weight = np.repeat(np.exp2(centers.astype(float)), np.diff(v.indptr))
        v.data[word] *= weight[word]
        np.testing.assert_array_equal(v.indices, q.indices)
        np.testing.assert_array_equal(v.indptr, q.indptr)
        check(np.all(v.data > 0.), 'Missing posting')
    else:
        check(mode == 'Full', 'Method')
    return v


def stream(v, index, gold, ref=None, centers=None):
    tr = index.T
    table = np.zeros((len(gold), 2))
    for a in range(0, len(gold), 16):
        slab = (v[a:a + 16] @ tr).toarray()
        for i, row in enumerate(slab, a):
            table[i] = utility(row, *gold[i])
            if i < 32:
                if ref is not None:
                    s, b = ref
                    expected = s[i] + np.exp2(float(centers[i])) * b[i]
                    np.testing.assert_allclose(row, expected, atol=2.e-12, rtol=2.e-12)
                np.testing.assert_allclose(table[i], explicit(row, *gold[i]), atol=1.e-11, rtol=0.)
    return table


def paired(values, groups, seed):
    _, row = np.unique(groups, return_inverse=True)
    counts = np.bincount(row)
    rng = np.random.default_rng(seed)
    out = {}
    for name in REFS:
        diff = values['Window'] - values[name]
        total = np.column_stack([np.bincount(row, weights=t) for t in diff.T])
        out[name] = [diff.mean(0), (diff > 1.e-9).sum(0), (diff < -1.e-9).sum(0), total, []]
    for _ in range(64):
        sample = rng.integers(len(counts), size=(64, len(counts)))
        size = counts[sample].sum(axis=1)
        for item in out.values():
            item[-1].append(item[3][sample].sum(axis=1) / size[:, None])
    return {k: (m, w, l, np.vstack(z)) for k, (m, w, l, _, z) in out.items()}


def describe(data):
    result = {}
    for name, (mean, win, loss, samples) in data.items():
        bounds = np.quantile(samples, [.025, .975], axis=0)
        result[name] = {}
        for j, field in enumerate(('ndcg', 'recall')):
            v = dict(mean=float(mean[j]), ci=bounds[:, j].tolist())
            if win is not None:
                v.update(wins=int(win[j]), losses=int(loss[j]))
            result[name][field] = v
    return result


def qualify(overall, domains):
    check(set(overall) == set(REFS) and set(domains) == set(SOURCES), 'Panel')
    controls = all(overall[k]['ndcg']['mean'] >= .002 and overall[k]['ndcg']['ci'][0] > 0.
                   for k in NAMES[1:])
    retain = all(overall[k]['ndcg']['ci'][0] >= -.002 for k in ('Full', 'Semantic'))
    recall = all(overall[k]['recall']['ci'][0] >= -.002 for k in REFS if k != 'Lexical')
    local = all(d['delta']['Cut']['ndcg']['mean'] >= 0. for d in domains.values())
    costs = all(d['arms']['Window'][k] < d['arms']['Full'][k]
                for d in domains.values() for k in ('mean', 'p95', 'bytes'))
    gates = dict(controls=controls, retain=retain, recall=recall, local=local, costs=costs)
    return dict(**gates, advance=all(gates.values()))


def transfer(name, model, seed, pin):
    q, full, compressed, gold, groups, inputs = corpus(name)
    x = features(q, compressed)
    decisions = predict(x, model)
    h, meta, previous = restore(SOURCES[name], STAGE, 'curve.npz')
    check(h == pin and meta['inputs'] == inputs and meta['domain'] == name, 'Population drift')
    np.testing.assert_array_equal(x, previous['x'])
    np.testing.assert_array_equal(groups, previous['groups'])
    del previous
    ref = [(q[:32, j].astype(float) @ compressed[:, j].T).toarray()
           for j in (slice(0, 32768), slice(32768, None))]
    scores, arms, raw = {}, {}, dict(group=groups, features=x)
    for mode in ('Full', 'Semantic', 'Lexical', *NAMES):
        use = mode in NAMES
        base = compressed if use else full
        centers = decisions.get(mode)
        v = encode(q, centers, mode)
        df = np.diff(base.indptr).astype('i8')
        visits = v.astype(bool).astype('i8') @ df
        if use:
            np.testing.assert_array_equal(visits, q.astype(bool).astype('i8') @ df)
            raw['choice_' + mode] = centers
        if mode == 'Semantic':
            df = df[:32768]
        elif mode == 'Lexical':
            df = df[32768:]
        raw['work_' + mode] = visits
        table = stream(v, base, gold, ref if use else None, centers)
        check(np.isfinite(table).all() and table.min() >= 0. and table.max() <= 1. + 1.e-12, 'Metrics')
        scores[mode] = table
        arms[mode] = dict(ndcg=float(table[:, 0].mean()), recall=float(table[:, 1].mean()),
                          mean=float(visits.mean()), p95=float(np.percentile(visits, 95)),
                          postings=int(df.sum()), bytes=int(df.sum() * 6 + (len(df) + 1) * 4))
        if use:
            arms[mode]['actions'] = [int((centers == k).sum()) for k in CENTERS]
        print(name, mode, len(table), flush=True)
    comparisons = paired(scores, groups, seed)
    return dict(arms=arms, delta=describe(comparisons)), dict(**raw, **scores), comparisons


def evaluate(out):
    sig, receipt, trained = restore(FIT, TRAINING, 'frozen.npz')
    check(receipt['model_seed'] == SEED, 'Training')
    files, results, data = {}, {}, []
    for src, dst, seed in [('FiQA', 'Antique', SEED), ('Antique', 'FiQA', SEED + 1)]:
        model = {k[len(src)+1:]: v for k, v in trained.items() if k.startswith(src + '_')}
        result, table, paired_data = transfer(dst, model, seed, receipt['parents'][dst])
        results[dst] = dict(source=src, bootstrap_seed=seed, **result)
        chunk(out, files, dst + '.npz', **table)
        data.append(paired_data)
    macro = {}
    for k in REFS:
        mean, samples = [(data[0][k][i] + data[1][k][i]) / 2 for i in (0, 3)]
        macro[k] = (mean, None, None, samples)
    report = describe(macro)
    return dict(parent=sig, files=files, domains=results, macro=report, summary=qualify(report, results),
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    offline()
    run('L2.72c-transfer', evaluate)
