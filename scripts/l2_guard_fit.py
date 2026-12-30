"""Estimate a fixed query transform on ANTIQUE FIT, no target scores."""

import resource

import numpy as np

from l1_encode import check
from l2_fiqa_run import run
from l2_guard import MODES, P, SEED, bins, features, frontier, pair_rows, train
from l2_rank_credit_run import DATA, labels
from l2_teacher_panel import chunk, offline
from l2_tile_audit import HYBRID, SOURCE, check_sparse, inputs


def evidence(queries, index, judgments):
    check(len(judgments) == queries.shape[0] and index.format == 'csc', 'Shape')
    doc = index.tocsr()
    doc.sort_indices()
    df = np.diff(index.indptr)
    background = np.empty((len(judgments), 100, P))
    pairs = []
    inverted = index.T
    for a in range(0, len(judgments), 16):
        slab = (queries[a:a + 16].astype(float) @ inverted).toarray()
        for i, row in enumerate(slab, a):
            known = np.asarray(judgments[i], dtype=int).reshape(-1, 2)
            ids, y = known.T
            unknown = frontier(row, ids)
            if i < 32:
                valid = np.ones(len(row), dtype=bool)
                valid[ids] = False
                ordered = np.argsort(-row, kind='stable')
                np.testing.assert_array_equal(ordered[valid[ordered]][:100], unknown)
            q = queries[i:i + 1]
            group = bins(q.indices, q.data, df, index.shape[0])
            take = np.r_[unknown, ids]
            x = features(doc, take, q.indices, q.data, group)
            np.testing.assert_allclose(x.sum(axis=1), row[take], rtol=1.e-11, atol=1.e-12)
            x /= np.sqrt(np.mean(row[unknown] ** 2))
            background[i] = x[:100]
            pairs.append(pair_rows(x[100:], y))
            if i + 1 in (32, 256, len(judgments)):
                print('Source feature replay', i + 1, flush=True)
    return background, pairs


def experiment(out):
    q, index = inputs()
    check_sparse(q, index)
    background, pairs = evidence(q, index, labels())
    updates, report, covariance, gradient = train(background, pairs)
    files = {}
    chunk(out, files, 'weights.npz', **updates, covariance=covariance, gradient=gradient)
    return dict(parent=HYBRID, documents=SOURCE, judgments=DATA, files=files, training_seed=SEED,
                coefficients={k: updates[k].tolist() for k in MODES}, **report,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    offline()
    run('L2.71a-frontier-fit', experiment)
