"""Single-address lexical posting lists from a frozen sparse semantic code."""

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l2_channel_account import bootstrap
from l2_fiqa_run import parent, run
from l2_keepprice import FIELD, feature_set, select
from l2_keepprice_run import MARGINAL, packed
from l2_marginal import metric
from l2_marginal_run import SOURCE, inputs

WIDTH = 16
ARMS = ('None', 'Complete', 'All', 'Routed', 'Shuffle')


def address(x, planes):
    check(planes.shape == (x.shape[1], 4), 'Projection shape')
    projection = x.astype(float) @ planes.astype(float)
    check(np.isfinite(projection).all(), 'Projection')
    return (projection >= 0.) @ np.array([1, 2, 4, 8], dtype=np.int32)


def remap(x, code, permute=False):
    check(x.format == 'csc' and x.has_canonical_format, 'Lexical columns')
    check(len(code) == x.shape[0] and (code >= 0).all() and (code < WIDTH).all(), 'Address')
    check(x.shape[1] * WIDTH < 2 ** 31, 'Index width')
    buckets = code[x.indices].copy()
    if permute:
        rng = np.random.default_rng(24102)
        for a, b in zip(x.indptr[:-1], x.indptr[1:], strict=True):
            rng.shuffle(buckets[a:b])
    words = np.repeat(np.arange(x.shape[1], dtype=np.int32), np.diff(x.indptr))
    y = sparse.csc_matrix((x.data, (x.indices, words * WIDTH + buckets)),
                          shape=(x.shape[0], WIDTH * x.shape[1]))
    check(y.nnz == x.nnz and y.has_canonical_format, 'Posting multiplicity')
    csr = y.tocsr()
    restored = sparse.csr_matrix((csr.data, csr.indices // WIDTH, csr.indptr), shape=x.shape)
    check(restored.has_canonical_format and (restored != x).nnz == 0, 'Collapse')
    return y


def visits(q, d):
    return np.asarray(q.sign().astype(float) @ np.diff(d.indptr)).ravel()


def gate(delta, work, payload):
    quality = all(delta[k]['ndcg']['mean'] >= .002 and delta[k]['ndcg']['ci'][0] > 0
                  for k in ('None', 'Complete', 'Shuffle'))
    recall = all(delta[k]['recall']['ci'][0] >= -.002 for k in ('None', 'Complete'))
    visits_ok = all(work['Routed'][k] <= work['Complete'][k] for k in ('mean', 'p95'))
    lex_ok = all(work['Routed'][k] <= .25 * work['All'][k] for k in ('lex', 'lex95'))
    size = payload['routed'] < payload['full']
    return dict(quality=quality, recall=recall, visits=visits_ok, lexical=lex_ok, size=size,
                passed=all((quality, recall, visits_ok, lex_ok, size)))


def experiment(out):
    _, mr = parent('m3901', MARGINAL)
    check(mr['source'] == SOURCE, 'Scale')
    alpha = mr['alpha']
    q, full, d, lq, ld, win, roles, ids, _ = inputs()
    items = feature_set(q, d, lq, ld, win, alpha, ids)
    q, lq = q[ids], lq[ids]
    planes = np.random.default_rng(24101).standard_normal((d.shape[1], 4)).astype('<f4')
    dc, qc = address(d, planes), address(q, planes)
    routed = remap(ld, dc)
    shuffled = remap(ld, dc, True)
    check(np.array_equal(routed.indptr, shuffled.indptr), 'List size mismatch')
    qroute = remap(lq.tocsc(), qc).tocsr()
    files = {}
    path = out / 'planes.f32'
    with path.open('xb') as f:
        planes.tofile(f)
    files[path.name] = digest(path)
    thin = packed(out, 'd192', d, files)
    lexical = packed(out, 'address', routed, files)
    matrix_size = path.stat().st_size
    payload = dict(semantic=thin, lexical=lexical, projection=matrix_size,
                   routed=thin + lexical + matrix_size,
                   full=int(6 * (full.nnz + ld.nnz) + 4 * (len(full.indptr) + len(ld.indptr))))
    check(lexical == 6 * ld.nnz + 4 * (WIDTH * ld.shape[1] + 1), 'Pointers')
    anchor = q.copy()
    anchor.data *= np.concatenate([select(t, 'SemanticCap')[:t[3]] for t in items])
    anchor.eliminate_zeros()
    sem = visits(anchor, d)
    extra = visits(qroute, routed)
    check(np.array_equal(extra, visits(qroute, shuffled)), 'Work pairing')
    check((extra <= visits(lq, ld)).all(), 'Duplicate work')
    lexical_work = {'All': visits(lq, ld), 'Routed': extra, 'Shuffle': extra}
    work = {}
    for name in ARMS:
        lex = lexical_work.get(name, np.zeros_like(sem))
        cost = (visits(q, d) if name == 'Complete' else sem) + lex
        work[name] = dict(mean=float(cost.mean()), p95=float(np.percentile(cost, 95)),
                          lex=float(lex.mean()), lex95=float(np.percentile(lex, 95)),
                          empty_lex=int((lex == 0).sum()))
    rows = {k: [] for k in ARMS}
    for n in (32, 256, len(ids)):
        for lo in range(len(rows['None']), n, 16):
            sl = slice(lo, min(lo + 16, n))
            baseline = (anchor[sl].astype(float) @ d.T).toarray()
            complete = (q[sl].astype(float) @ d.T).toarray()
            all_words = (lq[sl].astype(float) @ ld.T).toarray()
            words = qroute[sl].astype(float)
            real = (words @ routed.T).toarray()
            fake = (words @ shuffled.T).toarray()
            if lo == 0:
                direct = all_words[:10] * (qc[:10, None] == dc)
                np.testing.assert_allclose(real[:10], direct, rtol=0., atol=1.e-12)
            for j, i in enumerate(ids[sl]):
                gold = roles['positives'][i]
                rows['None'].append(metric(baseline[j], gold)[0, :2])
                rows['Complete'].append(metric(complete[j], gold)[0, :2])
                for key, value in [('All', all_words), ('Routed', real), ('Shuffle', fake)]:
                    rows[key].append(metric(baseline[j] + alpha * value[j], gold)[0, :2])
        check(all(len(v) == n and np.isfinite(v).all() for v in rows.values()), 'Partial scores')
        print('Scored', n, flush=True)
    scores = {k: np.array(x) for k, x in rows.items()}
    path = out / 'fit.npz'
    with path.open('xb') as f:
        np.savez(f, **scores, ids=ids, sem=sem, extra=extra, qc=qc, dc=dc)
    files[path.name] = digest(path)
    delta = bootstrap({k: scores['Routed'] - v for k, v in scores.items() if k != 'Routed'},
                      np.take(roles['component'], ids))
    table = {k: dict(zip(FIELD, v.mean(0).tolist(), strict=True)) for k, v in scores.items()}
    summary = gate(delta, work, payload)
    summary.update(queries=len(ids), documents=d.shape[0], postings=int(ld.nnz), paired=True)
    return dict(source=SOURCE, marginal=MARGINAL, files=files, summary=summary, payload=payload,
                seed_planes=24101, seed_permutation=24102, work=work, table=table, delta=delta,
                documents=np.bincount(dc, minlength=WIDTH).tolist(), queries=np.bincount(qc, minlength=WIDTH).tolist())


if __name__ == '__main__':
    run('L2.41a-address', experiment)
