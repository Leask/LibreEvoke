"""L2.33: train and replay a conditional split on already exposed JP TRAIN."""

import argparse
import fcntl
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_angle_parent import DENSE
from l2_bank_eval import account, lexical, score
from l2_bank_run import W_SHA
from l2_bipolar import ARMS, assess, calibration, fit, hot, route
from l2_exposure import postings
from l2_exposure_run import dense_input
from l2_merge_run import source
from l2_metrics import evaluate
from l2_probe_run import BUDGET, read
import l2_screen as base
from l2_tokenflux_fit_run import WEIGHT, pruning


def local(q, d, sizes, scale, bias):
    repeated = q[np.repeat(np.arange(len(sizes)), sizes)]
    raw = np.asarray(repeated.multiply(d).sum(axis=1)).ravel()
    return raw.astype(float) / scale + bias


def inputs():
    db, sha, sizes, keep, doc, q, d = source()
    check(digest(DENSE / 'receipt.json') == W_SHA, 'Teacher identity')
    (tq, td), ref, _ = dense_input(sizes)
    q.sort_indices()
    d.sort_indices()
    anchor = base.ROOT / 'results/s2401'
    r = read(anchor / 'receipt.json')
    check(WEIGHT == digest(anchor / 'receipt.json') == read(anchor / 'done.json')['receipt']
          and digest(anchor / 'scores.npz') == r['scores'] and not (anchor / 'failure.json').exists()
          and r['budget'] == sha, 'Weight anchor')
    with np.load(anchor / 'scores.npz', allow_pickle=False) as f:
        fixed = dict(f)
    check(np.array_equal(fixed['sizes'], sizes[keep]) and np.array_equal(fixed['grade'], db['grade'][doc]),
          'Judgment alignment')
    return db, sha, sizes, keep, doc, q, d, tq, td, ref, fixed, r


def smoke(model, x, v, tq, td):
    docs, emit = route(model, x[:32], v, tq[:32], td, prefix=32)
    old = (x[:32].astype(float) @ v.T).toarray()
    visits = postings(x[:32], v)
    for arm in ARMS:
        q = emit(arm, 0., False)
        check(np.allclose((q @ docs.T).toarray(), old, atol=1.e-11, rtol=0.), 'Prefix identity')
        q = emit(arm, .5)
        check(np.array_equal(postings(q, docs), visits), 'Prefix work')
    print('32 first queries, 32 axes: parent reconstruction OK', flush=True)


def cut(q, d):
    docs, select = pruning(q, d)
    return select(q), docs


def learn(out, x, v, tq, td, y, n, scale, bias):
    keys = hot(x, v)
    check(len(keys) >= 32 and len(y) == 7055 and len(n) == 398, 'Training scope')
    model = fit(keys, v, td)
    smoke(model, x, v, tq, td)
    docs, emit = route(model, x, v, tq, td)
    original = local(x.astype(float), v, n, scale, bias)
    learn = {}
    for arm in ARMS:
        if arm == 'Flip':
            continue
        before = local(emit(arm, 0., False), docs, n, scale, bias)
        check(np.allclose(original, before, atol=1.e-11, rtol=0.), 'Zero replay')
        change = (local(emit(arm, .5, False), docs, n, scale, bias) - before) * 2.
        midpoint = local(emit(arm, .25, False), docs, n, scale, bias)
        check(np.allclose(original + .25 * change, midpoint, atol=1.e-11, rtol=0.), 'Non-affine score')
        learn[arm] = calibration(original, change, y, n)
        check(learn[arm]['pairs'] == 34828, 'Strict count')
    with (out / 'model.npz').open('xb') as f:
        np.savez(f, **model)
    base.save(out / 'fit.json', learn)
    print('Frozen', len(keys), {k: a['beta'] for k, a in learn.items()}, flush=True)
    return model, learn, docs, emit


def run(out):
    db, sha, sizes, keep, doc, q0, d0, tq, td, ref, fixed, r = inputs()
    base.save(out / 'lock.json', dict(budget=sha, weight=WEIGHT, teacher=W_SHA,
                                     rows=np.flatnonzero(~keep).tolist(), arms=ARMS, seeds=[23301, 23302]))
    stats, table, fitted, work, routing = {}, {}, {}, {}, {}
    scale = db['scale']
    for stage, mask, sel in [('fit', ~keep, ~doc), ('rest', keep, doc)]:
        q, d = q0[mask], d0[sel]
        y, n = db['grade'][sel], sizes[mask]
        bias = db['offset'][sel]
        x, v = cut(q, d)
        if stage == 'fit':
            model, learned, docs, emit = learn(out, x, v, tq[mask], td[sel], y, n, scale, bias)
        else:
            check(digest(out / 'model.npz') == frozen, 'Model drift')
            docs, emit = route(model, x, v, tq[mask], td[sel])
            c = read(BUDGET / 'receipt.json')['markets']['jp']['calibration']
            lex = lexical(db['docs'], [db['qs'][i] for i in np.flatnonzero(mask)],
                          [db['docs'][i] for i in np.flatnonzero(sel)])
            lx = (lex[0] @ lex[1].tocsc().T).toarray() * (c['alpha'] / c['scale']['lexical'])
        visits = postings(x, v)
        keyed = emit('Student', learned['Student']['beta'])
        routing[stage] = dict(parent_count=int(v.nnz), child_count=int(docs.nnz), parent_keys=int(x.nnz),
                              child_keys=int(keyed.nnz), queries=len(n), split=int(v[:, model['keys']].nnz),
                              tagged=int(docs[:, v.shape[1]:].nnz))
        saved = dict(grade=y, sizes=n, visits=visits)
        sparse.save_npz(out / (stage + '-docs.npz'), docs, compressed=False)
        for arm in ('Weight', 'zero', *ARMS, 'WeMM'):
            if arm == 'WeMM':
                own = ref[sel]
            else:
                u, rows = (q, d) if arm == 'zero' else (x, v)
                if arm in ARMS:
                    beta = learned['Student' if arm == 'Flip' else arm]['beta']
                    u, rows = emit(arm, beta), docs
                    check(np.array_equal(postings(u, rows), visits) and v.nnz == rows.nnz, 'Work')
                    sparse.save_npz(out / (stage + '-' + arm + '.npz'), u, compressed=False)
                own = local(u, rows, n, scale, bias)
            saved[arm] = own
            if stage == 'fit':
                s = evaluate(own, y, n)
                fitted[arm] = dict(ndcg=float(s[:, 0].mean()), strict=float(s[:, 1].mean()))
                continue
            if arm == 'WeMM':
                grid = tq[mask] @ td[sel].T
            else:
                grid = (u @ rows.tocsc().T).toarray().astype(float) / scale + lx
                work[arm] = account(u, rows, lex)
            stats[arm], table[arm] = score(grid, own, y, n)
            del grid
            saved[arm + '_e'] = table[arm][0]
            if arm in ('zero', 'Weight'):
                check(np.array_equal(own, fixed[arm]) and
                      np.array_equal(fixed[arm + '_e'], table[arm][0], equal_nan=True)
                      and all(r['work'][arm][k] == z for k, z in work[arm].items()), 'Historical replay')
            elif arm != 'WeMM':
                check(work[arm] == work['Weight'], 'Changed traffic')
            print('Judged', arm, flush=True)
        with (out / (stage + '.npz')).open('xb') as file:
            np.savez(file, **saved)
        if stage == 'fit':
            frozen = digest(out / 'model.npz')
    size = sum(model[k].nbytes for k in ('keys', 'idf', 'Student', 'Student_mid', 'Student_sd'))
    return dict(**assess(table, fitted), budget=sha, teacher=W_SHA, weight=WEIGHT, fit=fitted,
                calibration=learned, stats=stats, work=work, routing=routing,
                query_bytes=size, axis_bytes=model['axis'].nbytes + model['median'].nbytes,
                atoms=len(model['keys']), labels=int(model['n'].sum()),
                balance=[float(model['share'].min()), float(model['share'].max())],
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
