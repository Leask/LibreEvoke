"""L2.31: account for observed work and ranking changes on exposed JP TRAIN."""

import argparse
import fcntl
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_bank_eval import lexical, score
from l2_drift import PARTS, bounds, bracket, hybrids, margins
from l2_exposure import postings
from l2_merge_run import source
from l2_metrics import delta
from l2_probe_run import BUDGET, read
import l2_screen as base
from l2_tokenflux_fit import ARMS
from l2_tokenflux_fit_run import pruning, WEIGHT

SOURCE = 'bd3c6d2d3d256b4e113ef3472415b25348a541620e84de597339ec28c7313d3e'
METRICS = ('known', 'ndcg', 'strict', 'visits')


def summarize(x):
    use = np.isfinite(x)
    return delta(x[use], np.zeros(use.sum()))


def run(out):
    parent = out.parent / 'g3001'
    r = read(parent / 'receipt.json')
    check(not (parent / 'failure.json').exists() and
          digest(parent / 'receipt.json') == read(parent / 'done.json')['receipt'] == SOURCE
          and r['weight'] == WEIGHT and digest(parent / 'lock.json') == r['lock'], 'Parent')
    for k, h in r['files'].items():
        check(digest(parent / k) == h, 'Changed source')
    for k, h in r['code'].items():
        check(digest(base.CODE / k) == h, 'Source version')
    with np.load(parent / 'scores.npz', allow_pickle=False) as f:
        reference = dict(f)
    db, sha, sizes, keep, doc, q0, d0 = source()
    check(sha == r['budget'], 'Roster')
    q, d = q0[keep], d0[doc]
    q.sort_indices()
    d.sort_indices()
    docs, cut = pruning(q, d)
    anchor = cut(q)
    y, n = db['grade'][doc], sizes[keep]
    check(np.array_equal(reference['grade'], y) and np.array_equal(reference['sizes'], n), 'List drift')
    price = docs.getnnz(axis=0)
    lex = lexical(db['docs'], [db['qs'][i] for i in np.flatnonzero(keep)],
                  [db['docs'][j] for j in np.flatnonzero(doc)])
    c = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
    fixed = postings(*lex)
    base.save(out / 'lock.json', dict(source=SOURCE, weight=WEIGHT, budget=sha, arms=ARMS,
                                     parts=PARTS, measures=METRICS, lists=len(n)))

    def observe(x, replay=None):
        repeated = x[np.repeat(np.arange(len(n)), n)]
        local = np.asarray(repeated.multiply(docs).sum(axis=1)).ravel().astype(float)
        own = local / db['scale'] + db['offset'][doc]
        matrix = (x @ docs.tocsc().T).toarray().astype(float) / db['scale'] + lx
        _, metrics = score(matrix, own, y, n)
        visits = fixed + postings(x, docs)
        if replay:
            w = r['work'][replay]
            check(np.array_equal(reference[replay], own)
                  and np.array_equal(reference[replay + '_e'], metrics[0], equal_nan=True)
                  and w['count'] == docs.nnz + lex[1].nnz
                  and w['mean'] == visits.mean() and w['p95'] == np.quantile(visits, .95), 'Endpoint')
        return np.array([*metrics, visits])

    original = observe(anchor, 'Weight')
    result = {}
    files = {}
    for arm in ARMS:
        after = sparse.load_npz(parent / (arm + '-q.npz'))
        cube = np.stack([original if i == 0 else observe(x, arm if i == 7 else None)
                         for i, x in enumerate(hybrids(anchor, after))])
        attribution = margins(cube)
        target = postings(after, docs)
        low, high, p, valid = bracket(q, anchor, price, target)
        lower, upper = observe(low), observe(high)
        ref = lower + p * (upper - lower)
        check(np.allclose(ref[-1, valid], cube[7, -1, valid], atol=1.e-9, rtol=0.)
              and np.array_equal(valid, target <= postings(q, docs)), 'Work bracket')
        check(np.count_nonzero(attribution[0, -1]) == 0, 'Amplitude changed work')
        data = {}
        parts = [*attribution, attribution[1] + attribution[2], cube[7] - original]
        for m, metric in enumerate(METRICS):
            names = (*PARTS, 'support', 'total')
            row = {k: summarize(effect[m]) for k, effect in zip(names, parts, strict=True)}
            if metric != 'visits':
                row['matched'] = summarize((cube[7, m] - ref[m])[valid])
                row['bounds'] = bounds(cube[7, m], ref[m], valid)
                row['unmatched'] = int((~valid & np.isfinite(ref[m])).sum())
            data[metric] = row
        dst = out / (arm + '.npz')
        with dst.open('xb') as f:
            np.savez(f, cube=cube, parts=attribution, lower=lower, upper=upper, p=p, valid=valid)
        files[dst.name] = digest(dst)
        result[arm] = data
        print('Verified', arm, valid.sum(), flush=True)
    vals = np.array([[result[arm]['ndcg'][k]['mean'] for k in ('common', 'support')] for arm in ARMS])
    negative = (vals < 0.).all(axis=0)
    majority = (vals < vals[:, ::-1]).sum(axis=0) >= 4
    main_effect = negative & majority
    decision = 'common' if main_effect[0] else 'support' if main_effect[1] else 'mixed'
    return dict(results=result, decision=decision, files=files, source=SOURCE,
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run')
    name = parser.parse_args().run
    check(name.isalnum() and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / name
        out.mkdir()
        start = time.monotonic()
        try:
            record = run(out)
            base.save(out / 'receipt.json', dict(
                **record, lock=digest(out / 'lock.json'), elapsed=time.monotonic() - start))
            base.save(out / 'done.json', dict(receipt=digest(out / 'receipt.json')))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
