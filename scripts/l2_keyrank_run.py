"""L2.34: learn document impact from local ranks on historic JP TRAIN."""

import argparse
import fcntl
import os
import time
import traceback

import numpy as np

from l1_encode import check, digest
from l2_bank_eval import account, lexical, score
from l2_bipolar_run import cut, local
from l2_exposure import postings
from l2_keyrank import ARMS, assess, buckets, features, pairs, recode, train
from l2_merge_run import source
from l2_metrics import evaluate
from l2_probe_run import BUDGET, read
import l2_screen as base

PARENT = '2c36c367296c04f51d9a0f571f18cc6a7ed1e2ec615e23fbe8c706162df9af27'


def controls(folder, name, n, y):
    receipt = read(folder / 'receipt.json')
    check(PARENT == digest(folder / 'receipt.json') == read(folder / 'done.json')['receipt']
          and not (folder / 'failure.json').exists()
          and receipt['lock'] == digest(folder / 'lock.json'), 'Parent run')
    path = folder / (name + '.npz')
    check(digest(path) == receipt['files'][path.name], 'Previous scores')
    with np.load(path, allow_pickle=False) as f:
        row = dict(f)
    check(np.array_equal(row['sizes'], n) and np.array_equal(row['grade'], y), 'Changed judgments')
    return row


def verify_ranks(d, bins, end):
    mat = d.tocsc()
    df = mat.getnnz(axis=0)
    band = (100 * df >= d.shape[0]).astype(int) + (10 * df >= d.shape[0])
    for i in range(d.indptr[end]):
        k, z = d.indices[i], d.data[i]
        values = mat.data[mat.indptr[k]:mat.indptr[k + 1]]
        rank = 3 * (int((values < z).sum()) + int((values <= z).sum())) // (2 * len(values))
        check(3 * band[k] + rank == bins[0, i], 'Incorrect conditional rank')
    for j in (0, 1):
        codes = d.indices.astype(np.int64) * 9 + bins[j]
        counts = np.bincount(codes, minlength=9 * d.shape[1])
        if not j:
            ref = counts
        else:
            check(np.array_equal(counts, ref), 'Sham drift')


def fit(out, semantic, lexical_part, n, y, base_scores):
    p = pairs(y, n)
    check(len(n) == 398 and len(p[0]) == 34828, 'Training lists')
    sets = []
    for j in range(2):
        parts = []
        for q, d, bins, factor in (semantic, lexical_part):
            parts.append(features(q, d, bins[j], n) * factor)
        z = np.column_stack(parts)
        check(np.allclose(base_scores, z.sum(1), rtol=1.e-5, atol=2.e-6), 'Baseline partition')
        sets.append(z)
    result = {}
    for arm in ARMS:
        data = sets[int(arm == 'Sham')]
        model = train(arm, data, p)
        test = train(arm, 100. * data, p)
        error = np.max(abs(np.array(test['factors']) - model['factors']))
        check(error < 1.e-4, 'Units')
        result[arm] = dict(**model, unit_error=float(error))
    base.save(out / 'training.json', result)
    print('Verified scale and locked slopes', flush=True)
    return result


def run(out):
    db, sha, sizes, keep, doc, q0, d0 = source()
    q0.sort_indices()
    d0.sort_indices()
    c = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
    ls = c['alpha'] / c['scale']['lexical']
    scale = db['scale']
    parent = out.parent / 'p3301'
    check(read(parent / 'receipt.json')['budget'] == sha, 'Base')
    base.save(out / 'lock.json', dict(parent=PARENT, budget=sha, arms=ARMS, fit=np.flatnonzero(~keep).tolist(),
                                     thresholds=[.01, .1], seeds=[23401, 23402, 23403, 23404]))
    fitted, table, work, stats, hist = {}, {}, {}, {}, {}
    for stage, mask, sel in [('fit', ~keep, ~doc), ('rest', keep, doc)]:
        n, y = sizes[mask], db['grade'][sel]
        offset = db['offset'][sel]
        frozen = controls(parent, stage, n, y)
        q, d = q0[mask], d0[sel]
        x, v = cut(q, d)
        t, b = lexical(db['docs'], [db['qs'][i] for i in np.flatnonzero(mask)],
                       [db['docs'][j] for j in np.flatnonzero(sel)])
        t.sort_indices()
        b.sort_indices()
        seed = 23401 if stage == 'fit' else 23403
        sem, lex = buckets(v, seed), buckets(b, seed + 1)
        hist[stage] = [np.bincount(g[0], minlength=9).tolist() for g in (sem, lex)]
        check(np.diff(x.indptr).min() > 0, 'Empty route')
        for z, group in ((b, lex), (v, sem)):
            verify_ranks(z, group, int(n[:32].sum()))
        ones = np.zeros(len(y))
        check(np.allclose(local(t, b, n, 1., ones) * ls, offset, rtol=1.e-10, atol=1.e-11), 'Lexical')
        if stage == 'fit':
            training = fit(out, (x, v, sem, 1. / scale), (t, b, lex, ls), n, y, frozen['Weight'])
        else:
            check(training == read(out / 'training.json'), 'Parameters')
        visits = postings(t, b) + postings(x, v)
        saved = dict(sizes=n, grade=y, visits=visits)
        for arm in ('Weight', 'zero', *ARMS):
            u, a, word = (q, d, b) if arm == 'zero' else (x, v, b)
            if arm in ARMS:
                factors = np.asarray(training[arm]['factors'])
                j = int(arm == 'Sham')
                a = recode(v, sem[j], factors[:9], True)
                word = recode(b, lex[j], factors[9:], False)
                check((a.sign() != v.sign()).nnz == (word.sign() != b.sign()).nnz == 0
                      and np.array_equal(postings(t, word) + postings(u, a), visits), 'Changed support')
            lx = offset if arm in ('Weight', 'zero') else local(t, word, n, 1., ones) * ls
            own = local(u, a, n, scale, lx)
            saved[arm] = own
            if arm in ('Weight', 'zero'):
                check(np.array_equal(own, frozen[arm]), 'Endpoint drift')
            if stage == 'fit':
                result = evaluate(own, y, n)
                fitted[arm] = dict(ndcg=float(result[:, 0].mean()), strict=float(result[:, 1].mean()))
                continue
            grid = (u @ a.tocsc().T).toarray().astype(float) / scale
            grid += (t @ word.tocsc().T).toarray() * ls
            stats[arm], table[arm] = score(grid, own, y, n)
            del grid
            saved[arm + '_e'] = table[arm][0]
            work[arm] = account(u, a, (t, word))
            if arm in ('Weight', 'zero'):
                check(np.array_equal(table[arm][0], frozen[arm + '_e'], equal_nan=True), 'Exposure')
            else:
                check(work[arm] == work['Weight'], 'Posting budget')
            print('Verified', arm, flush=True)
        nd, strict = evaluate(frozen['WeMM'], y, n).T
        if stage == 'fit':
            fitted['WeMM'] = dict(ndcg=float(nd.mean()), strict=float(strict.mean()))
        else:
            table['WeMM'] = (frozen['WeMM_e'], nd, strict)
            stats['WeMM'] = dict(ndcg=float(nd.mean()), strict=float(np.nanmean(strict)),
                                 known_e_100=float(np.nanmean(frozen['WeMM_e'])))
            saved['WeMM_e'] = frozen['WeMM_e']
        with (out / (stage + '.npz')).open('xb') as f:
            np.savez(f, **saved, WeMM=frozen['WeMM'])
    return dict(**assess(table, fitted), fit=fitted, work=work, stats=stats, bins=hist, training=training,
                parent=PARENT, budget=sha,
                files={p.name: digest(p) for p in out.iterdir() if p.is_file() and p.name != 'lock.json'},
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
