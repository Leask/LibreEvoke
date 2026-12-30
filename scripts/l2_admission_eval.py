"""One full-corpus, fixed-cost transfer on the preexisting FiQA fit rows."""

import json
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_admission import Catalog, MODES, SEED
from l2_admission_fit import CREDIT, offline
from l2_fiqa_run import CODE, ROOT, parent, run, save
from l2_marginal import metric
from l2_tile_audit import check_sparse, payload
from l2_tile_replay import FIT, SOURCE, small_input

LEARN = 'k6802'
REPLAY = 'f6b9665168fea785dc7e9ab6e880d0ae41b47049544d348015089f9317a5e77c'


def frozen():
    h = digest(ROOT / 'results' / LEARN / 'receipt.json')
    folder, fitted = parent(LEARN, h)
    check(fitted['parent'] == CREDIT and fitted['learner_seed'] == SEED, 'Training provenance')
    for k, sig in fitted['code'].items():
        check(digest(CODE / k) == sig, 'Training drift: ' + k)
    check(digest(CODE / 'l2_tile_replay.py') == REPLAY, 'FiQA layout')
    with np.load(folder / 'weights.npz', allow_pickle=False) as z:
        model = dict(z)
    check({name: w.tolist() for name, w in model.items()} == fitted['weights'], 'Model drift')
    return h, model


def labels():
    folder, _ = parent('f3901', SOURCE)
    marginal, _ = parent('m3901', FIT)
    with np.load(marginal / 'fit.npz', allow_pickle=False) as z:
        ids = z['ids']
    roles = json.loads((folder / 'roles.json').read_text())
    np.testing.assert_array_equal(ids, np.flatnonzero(~np.asarray(roles['held'])))
    gold = [roles['positives'][i] for i in ids]
    check(len(gold) == 3096 and all(0 < len(y) == len(set(y)) and min(y) >= 0 and max(y) < 57600
                                  for y in gold), 'FiQA FIT only')
    return gold, np.take(roles['component'], ids)


def roundtrip(x, folder, name):
    check(x.format == 'csc' and x.has_canonical_format and x.shape[0] <= 65536 and x.nnz < 2 ** 31, 'Index')
    cols = (x.indptr.astype('<i4'), x.indices.astype('<u2'), x.data.astype('<f2'))
    proof = payload(folder, name, cols)
    with (folder / name).open('rb') as f:
        ptr, doc, val = (np.fromfile(f, dtype=v.dtype, count=len(v)) for v in cols)
        check(not f.read(1) and proof['size'] == (len(x.indptr) + x.nnz) * 4, 'Index bytes')
    for a, b in zip((ptr, doc, val), (x.indptr, x.indices, x.data), strict=True):
        np.testing.assert_array_equal(a, b)
    return sparse.csc_matrix((val.astype(float), doc.astype('i4'), ptr), shape=x.shape), proof


def reference(scores, gold):
    ordered = -np.sort(-scores)
    discount = 1. / np.log2(np.arange(2., 12.))
    gain = recall = 0.
    for i in gold:
        if scores[i] <= 0.:
            continue
        tied = np.flatnonzero(ordered == scores[i])
        gain += discount[tied[tied < 10]].sum() / len(tied)
        recall += (tied < 100).mean()
    return gain / discount[:len(gold)].sum(), recall / len(gold)


def score(q, index, gold):
    check(len(gold) == q.shape[0] and q.shape[1] == index.shape[1], 'Evaluation dimensions')
    cost = q.astype(bool).astype('i8') @ np.diff(index.indptr).astype('i8')
    scores = np.zeros((q.shape[0], 2))
    inverted = index.T
    for a in range(0, len(gold), 16):
        slab = (q[a:a + 16].astype(float) @ inverted).toarray()
        for i, row in enumerate(slab, a):
            scores[i] = metric(row, gold[i])[0, :2]
            if i < 32:
                np.testing.assert_allclose(scores[i], reference(row, gold[i]), rtol=0., atol=1.e-12)
    return scores, cost


def compare(scores, groups):
    unique, row = np.unique(groups, return_inverse=True)
    sizes = np.bincount(row)
    report = {}
    for name, values in scores.items():
        if name == 'Rank':
            continue
        delta = scores['Rank'] - values
        check(len(delta) == len(groups), 'Components')
        totals = np.column_stack([np.bincount(row, weights=v) for v in delta.T])
        draws = []
        # Replay identical group draws for all comparisons without a large 3D allocation.
        rng = np.random.default_rng(SEED)
        for _ in range(64):
            sample = rng.integers(len(unique), size=(64, len(unique)))
            draws.append(totals[sample].sum(1) / sizes[sample].sum(1)[:, None])
        limits = np.quantile(np.vstack(draws), [.025, .975], axis=0)
        report[name] = {}
        for i, field in enumerate(('ndcg', 'recall')):
            col = delta[:, i]
            report[name][field] = dict(mean=float(col.mean()), ci=limits[:, i].tolist(),
                                       wins=int((col > 1.e-8).sum()), losses=int((col < -1.e-8).sum()))
    return report


def qualify(report, arms):
    check(set(arms) == set(MODES) and set(report) == set(MODES) - {'Rank'}, 'Incomplete panel')
    gates = dict(
        rank=all(y['ndcg']['mean'] >= .002 and y['ndcg']['ci'][0] > 0.
                 for k, y in report.items() if k != 'Full'),
        ndcg=report['Full']['ndcg']['ci'][0] >= -.002,
        recall=all(y['recall']['ci'][0] >= -.002 for y in report.values()),
        cost=all(arms['Rank'][k] < arms['Full'][k] for k in ('size', 'mean', 'p95')),
    )
    return dict(**gates, advance=all(gates.values()))


def evaluate(out):
    h, model = frozen()
    files = {'freeze.json': save(out / 'freeze.json', dict(parent=h, controls=MODES, seed=SEED))}
    q, base = small_input()
    check_sparse(q, base)
    sem, lex = base[:, :32768].tocsr(), base[:, 32768:]
    bank = Catalog(sem, np.bincount(lex.indices, minlength=sem.shape[0]))
    thin = cut(sem, 96)
    gold, groups = labels()
    arms, scores, work = {}, {}, {}
    for name in MODES:
        start = time.monotonic()
        x = bank.variant(name, model)
        if name == 'Cut':
            check((x != thin).nnz == 0, 'Top-96 equality')
        if name != 'Full':
            np.testing.assert_array_equal(x.getnnz(axis=0), thin.getnnz(axis=0))
        changed = (x != thin).getnnz(axis=1)
        compressed = sparse.hstack([x, lex], format='csc')
        with tempfile.TemporaryDirectory(dir=ROOT / 'tmp') as temp:
            index, proof = roundtrip(compressed, Path(temp), name)
        scores[name], work[name] = score(q, index, gold)
        if name not in ('Full', 'Cut'):
            np.testing.assert_array_equal(work[name], work['Cut'])
            check(proof['size'] == arms['Cut']['size'], 'Byte parity')
        lengths = np.diff(x.indptr)
        arms[name] = dict(**proof, semantic=int(x.nnz), postings=int(index.nnz), mean=float(work[name].mean()),
                          p95=float(np.percentile(work[name], 95)), ndcg=float(scores[name][:, 0].mean()),
                          recall=float(scores[name][:, 1].mean()), changed_docs=int((changed > 0).sum()),
                          new_postings=int(x.nnz - x.multiply(thin.sign()).nnz),
                          lengths=np.percentile(lengths, [0, 5, 50, 95, 100]).tolist(),
                          seconds=time.monotonic() - start)
        print('Verified', name, flush=True)
        del index, compressed, x
    report = compare(scores, groups)
    path = out / 'by_query.npz'
    with path.open('xb') as f:
        np.savez(f, **scores, work=work['Cut'], original_work=work['Full'], component=groups)
    files[path.name] = digest(path)
    return dict(parent=h, source=SOURCE, fit=FIT, files=files, bootstrap_seed=SEED, questions=len(groups),
                groups=len(set(groups.tolist())), summary=qualify(report, arms), arms=arms, paired=report,
                peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    offline()
    run('L2.68c-transfer', evaluate)
