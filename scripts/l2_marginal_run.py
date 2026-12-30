"""Identify full-background effects on NG85 FiQA fit, never on the readout."""

import json

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_fiqa_run import parent, run
from l2_marginal import columns, gate, interventions, scale

SOURCE = '967b5c187bec464eef9725e3354786f53e526990352a10145febed32b4efc3e4'


def inputs():
    d, _ = parent('f3901', SOURCE)
    roles = json.loads((d / 'roles.json').read_text())
    q, doc, lq, ld, win = [sparse.load_npz(d / (name + '.npz')) for name in ('q', 'd', 'lq', 'ld', 'win')]
    fit = np.flatnonzero(~np.array(roles['held']))
    test = np.flatnonzero(roles['held'])
    check(len(fit) == 3096 and len(test) == 1000, 'Partition')
    check(set(np.take(roles['component'], fit)).isdisjoint(np.take(roles['component'], test)), 'Overlap')
    return q, doc.tocsc(), cut(doc, 192).tocsc(), lq, ld.tocsc(), win, roles, fit, test


def data(out):
    q, full, d, lq, ld, _, roles, fit, _ = inputs()
    sem = scale(q, full, fit)
    lex = scale(lq, ld, fit)
    alpha = .1 * sem / lex
    print('Frozen scale', sem, lex, alpha, flush=True)
    results, utility, size = [], [], []
    for j, i in enumerate(fit):
        reference, changes, used = interventions(
            columns(d, q, i), columns(ld, lq, i), alpha, roles['positives'][i],
            verify=j < 4 or j % 512 == 0)
        results.append(reference)
        utility.append(changes)
        size.append(used)
        if j + 1 in (32, 256, 1024, 2048, len(fit)):
            print('Fit', j + 1, 'bound median', np.median(size), flush=True)
    lengths = np.array(list(map(len, utility)))
    scores = np.array(results)
    changes = np.vstack(utility)
    check(np.array_equal(lengths, (np.diff(q.indptr) + np.diff(lq.indptr))[fit]), 'Order')
    summary = gate(scores, lengths, changes)
    s = np.concatenate([x[:n] for x, n in zip(utility, np.diff(q.indptr)[fit], strict=True)])
    l = np.concatenate([x[n:] for x, n in zip(utility, np.diff(q.indptr)[fit], strict=True)])
    def audit(x):
        return dict(keys=len(x), affected=int((np.abs(x[:, 0]) > 1.e-8).sum()),
                    r100=int((np.abs(x[:, 1]) > 1.e-8).sum()),
                    benefit=float(x[:, 0].clip(min=0).sum()), harm=float((-x[:, 0]).clip(min=0).sum()))
    summary.update(semantic=audit(s), lexical=audit(l), ndcg=float(scores[:, 0].mean()),
                   recall=float(scores[:, 1].mean()), bound=np.percentile(size, [50, 95, 100]).tolist(),
                   queries=len(fit), documents=d.shape[0], replayed=sum(
                       j < 4 or j % 512 == 0 for j in range(len(fit))))
    with (out / 'fit.npz').open('xb') as f:
        np.savez(f, ids=fit, lengths=lengths, scores=scores, deltas=changes)
    return dict(source=SOURCE, semantic_scale=sem, lexical_scale=lex, alpha=alpha,
                files={'fit.npz': digest(out / 'fit.npz')}, summary=summary)


if __name__ == '__main__':
    run('L2.39a-intervention', data)
