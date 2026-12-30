"""CPU learner and locked one-shot readout on fully scored FiQA TRAIN."""

import time

import numpy as np
import torch

from l1_encode import check, digest
from l2_fiqa_run import parent, run, save
from l2_marginal import columns, metric, total
from l2_marginal_run import inputs, SOURCE
from l2_keepprice import (NAMES, decision, feature_set, fit, paired,
                          permute, predict, select, standard)

MARGINAL = 'f367bf7fbc00aae1aa1ecb3b4e7d54841db53f773b5aa96d92a9ffeff3ce61a0'
BASES = ('Full', 'Thin', 'Sparse384', 'Sparse192', 'BM25')


def packed(out, name, x, files):
    path = out / (name + '.csc')
    check(x.has_canonical_format and x.nnz < 2 ** 31, 'CSC')
    with path.open('xb') as f:
        for arr, dtype in [(x.indptr, '<i4'), (x.indices, '<i4'), (x.data, '<f2')]:
            v = arr.astype(dtype)
            check(np.array_equal(arr, v), 'Payload precision')
            v.tofile(f)
    check(path.stat().st_size == x.nnz * 6 + len(x.indptr) * 4, 'Payload bytes')
    files[path.name] = digest(path)
    return path.stat().st_size


def masks(items, name, estimates):
    offset = 0
    for x in items:
        lo, offset = offset, offset + len(x[1])
        if name in NAMES or name == 'Given':
            yield select(x, name, estimates[name][lo:offset] if name in estimates else None)
        else:
            keep = np.ones(len(x[1]), dtype=bool)
            if name.startswith('Sparse'):
                keep[x[3]:] = False
            if name == 'BM25':
                keep[:x[3]] = False
            yield keep


def score(q, doc, lq, ld, ids, roles, alpha, items, estimates, modes, out, files, label):
    result, work, summary = {}, {}, {}
    for name in modes:
        start = time.monotonic()
        keys = list(masks(items, name, estimates))
        sem = q[ids].copy()
        lex = lq[ids].copy()
        sem.data *= np.concatenate([k[:x[3]] for k, x in zip(keys, items, strict=True)])
        lex.data *= np.concatenate([k[x[3]:] for k, x in zip(keys, items, strict=True)])
        sem.eliminate_zeros()
        lex.eliminate_zeros()
        sem_visits = np.asarray(sem.sign().astype(float) @ np.diff(doc.indptr)).ravel()
        lex_visits = np.asarray(lex.sign().astype(float) @ np.diff(ld.indptr)).ravel()
        visits = sem_visits + lex_visits
        if name in NAMES or name == 'Given':
            cap = np.array([4 * int(t[1].sum()) // 5 for t in items])
            check((visits <= cap).all() and cap.min() > 0, 'Cap')
            utilization = float((visits / cap).mean())
        else:
            utilization = None
        work[name] = dict(mean=float(visits.mean()), p95=float(np.percentile(visits, 95)),
                          semantic=float(sem_visits.mean()), lexical=float(lex_visits.mean()),
                          usage=utilization, semantic_keys=int(sem.nnz), lexical_keys=int(lex.nnz),
                          empty=int(((np.diff(sem.indptr) + np.diff(lex.indptr)) == 0).sum()))
        values = []
        for j, i in enumerate(ids):
            a = total(columns(doc, sem, j))
            b = total(columns(ld, lex, j))
            values.append(metric(a + alpha * b, roles['positives'][i])[0, :2])
        result[name] = np.array(values)
        summary[name] = dict(ndcg=float(result[name][:, 0].mean()),
                             recall=float(result[name][:, 1].mean()), seconds=time.monotonic() - start)
        path = out / f'{label}-{name}.npz'
        with path.open('xb') as f:
            np.savez(f, ids=ids, scores=result[name], visits=visits, keep=np.concatenate(keys))
        files[path.name] = digest(path)
        print(label, name, 'finished', flush=True)
    return result, work, summary


def experiment(out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    folder, r = parent('m3901', MARGINAL)
    check(r['source'] == SOURCE and r['summary']['passed'], 'Insufficient intervention support')
    q, full, d, lq, ld, win, roles, train, readout = inputs()
    alpha = r['alpha']
    with np.load(folder / 'fit.npz', allow_pickle=False) as f:
        check(np.array_equal(f['ids'], train), 'Fit order')
        y = f['deltas'][:, 0].copy()
        lengths = f['lengths'].copy()
        reference = f['scores'][:, :2].copy()
    files = {}
    lexical = packed(out, 'lex', ld, files)
    payload = dict(Full=packed(out, 'd384', full, files) + lexical,
                   Thin=packed(out, 'd192', d, files) + lexical, lexical=lexical)
    items = feature_set(q, d, lq, ld, win, alpha, train)
    check(np.array_equal(lengths, [len(z[1]) for z in items]), 'Target shape')
    x, center = standard(items)
    placebo = permute(y, lengths, [z[3] for z in items])
    check(np.count_nonzero(placebo != y) > 0, 'Empty permutation')
    trace, control = {}, {}
    for name, labels in [('Learn', y), ('Shuffle', placebo)]:
        model, trace[name] = fit(x, labels, lengths)
        control[name] = model
        print(name, trace[name][0], trace[name][-1], flush=True)
        path = out / (name + '.npz')
        with path.open('xb') as f:
            np.savez(f, *[p.detach().numpy() for p in model.parameters()], mu=center[0], std=center[1])
        files[path.name] = digest(path)
    frozen = save(out / 'freeze.json', dict(parent=MARGINAL, files=files, train=trace))
    files['freeze.json'] = frozen
    fit_pred = dict(Given=y, Learn=predict(control['Learn'], x))
    res, tw, ts = score(q, d, lq, ld, train, roles, alpha, items, fit_pred,
                        ('Thin', 'Given', 'Learn', 'Impact'), out, files, 'fit')
    np.testing.assert_allclose(res['Thin'], reference, rtol=0., atol=1.e-12)
    check(digest(out / 'freeze.json') == frozen, 'Model lock')
    items = feature_set(q, d, lq, ld, win, alpha, readout)
    x, _ = standard(items, center)
    pred = {k: predict(m, x) for k, m in control.items()}
    with (out / 'prediction.npz').open('xb') as f:
        np.savez(f, **pred, ids=readout, lengths=[len(t[1]) for t in items])
    files['prediction.npz'] = digest(out / 'prediction.npz')
    result, work, table = {}, {}, {}
    for doc, modes in [(d, (*NAMES, 'Thin', 'Sparse192', 'BM25')), (full, ('Full', 'Sparse384'))]:
        a, b, c = score(q, doc, lq, ld, readout, roles, alpha, items, pred, modes, out, files, 'out')
        result.update(a)
        work.update(b)
        table.update(c)
    check(set(result) == set(NAMES + BASES), 'Readout missing')
    delta = paired(result, np.take(roles['component'], readout))
    metrics = decision(delta, work, payload)
    return dict(source=SOURCE, marginal=MARGINAL, files=files, payload=payload, trace=trace,
                permuted=int((placebo != y).sum()), summary=metrics, fit=ts, train_work=tw, work=work,
                evaluation=table, delta=delta, torch=torch.__version__)


if __name__ == '__main__':
    run('L2.39b-selector', experiment)
