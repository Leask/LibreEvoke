"""Apply a fitted document curve to the other market, without local refitting."""

import argparse
import fcntl
import json
import os
import time
import traceback

import numpy as np
from scipy import sparse

from l1_encode import check, digest
from l11_metrics import cut
from l2_exposure import distribution, exposure, postings
from l2_curve import decide, encode, features, fit, pairs, prune
from l2_gap import lexical
from l2_metrics import delta, describe, evaluate
from l2_probe_run import BUDGET, parent, read
import l2_screen as base

FIT = 1536


def prepare(loc, cfg):
    qs, docs, sizes, y = base.panel(loc, FIT, cfg)
    info = read(BUDGET / 'receipt.json')['markets'][loc]
    check(info['cap'] == {'jp': 348, 'es': 271}[loc], 'Changed cap')
    c = info['calibration']
    q = sparse.load_npz(BUDGET / (loc + '-multi-q.npz'))[:FIT]
    d = cut(sparse.load_npz(BUDGET / (loc + '-multi-d.npz'))[:len(docs)], info['cap'])
    kept, rms, bins = prune(d)
    orig = np.load(BUDGET / (loc + '-lexical.npy'), allow_pickle=False)[:len(docs)]
    x = features(q, kept, sizes, rms, bins)
    raw = q[np.repeat(np.arange(FIT), sizes)].multiply(kept)
    check(np.allclose(x.sum(axis=1), np.asarray(raw.sum(axis=1)).ravel(),
                      rtol=1.e-5, atol=2.e-6), 'Raw decomposition')
    x /= c['scale']['matched']
    offset = c['alpha'] * orig / c['scale']['lexical']
    real = pairs(x, offset, y, sizes)
    trained = dict(Linear=fit(*real, linear=True), Curve=fit(*real),
                   Sham=fit(*pairs(x, offset, y, sizes, sham=True)))
    return (qs, docs, sizes, y, info, q, d, kept, rms, bins, orig), trained


def market(loc, inputs, source, trained, saved):
    check({loc, source} == {'jp', 'es'}, 'No fitting on target')
    qs, docs, sizes, y, info, q, d, kept, rms, bins, orig = inputs
    c = info['calibration']
    params = dict(zero=None, Raw=np.ones(6), **{k: np.array(v['coef']) for k, v in trained.items()})
    lex = lexical(qs, docs, loc)
    cost = postings(*lex)
    v = q
    words = lex[1].tocsc().T
    saved[loc + '_grade'] = y
    saved[loc + '_sizes'] = sizes
    saved[loc + '_lex'] = cost
    stats, rows = {}, {}
    cuts = sizes.cumsum()
    for name, w in params.items():
        item = d if w is None else encode(kept, rms, bins, w)
        right = item.tocsc().T
        z, hits = np.empty(len(docs)), np.empty(FIT)
        visits = postings(v, item)
        people = []
        for a in range(0, FIT, 16):
            b = a + 16
            dot = (v[a:b] @ right).toarray()
            x = (lex[0][a:b] @ words).toarray()
            hits[a:b] = ((dot > 0) | (x > 0)).sum(axis=1)
            hybrid = dot / c['scale']['matched'] + c['alpha'] * x / c['scale']['lexical']
            for i in range(a, b):
                lo, hi = cuts[i] - sizes[i], cuts[i]
                check(np.allclose(x[i - a, lo:hi], orig[lo:hi], rtol=1.e-10, atol=1.e-10), 'Lexical')
                z[lo:hi] = hybrid[i - a, lo:hi]
                people.append(exposure(hybrid[i - a], lo, hi, y[lo:hi])[0])
        if name == 'zero':
            # Use the historical reduction order to replay the b01 baseline.
            raw = describe(q, d, sizes)[0]
            ref = raw / c['scale']['matched'] + c['alpha'] * orig / c['scale']['lexical']
            check(np.allclose(ref, z, rtol=1.e-5, atol=2.e-6), 'Frozen drift')
            check(np.allclose(np.nanmean(evaluate(ref, y, sizes), axis=0),
                              info['fit']['metrics']['matched_mix'], rtol=0, atol=1.e-12), 'History')
        # Evaluate every arm on the canonical within-slate reduction, as in b01.
        dot = np.asarray(v[np.repeat(np.arange(FIT), sizes)].multiply(item).sum(axis=1)).ravel()
        local = dot / c['scale']['matched'] + c['alpha'] * orig / c['scale']['lexical']
        check(np.allclose(local, z, rtol=1.e-5, atol=2.e-6), 'Slate')
        ndcg, strict = evaluate(local, y, sizes).T
        rows[name] = dict(ndcg=ndcg, strict=strict, known_e_100=np.array(people))
        saved.update({loc + '_' + name + '_' + k: value for k, value in dict(
            local=local, people=people, visits=visits, hits=hits, counts=np.diff(item.indptr)).items()})
        stats[name] = dict(**{k: float(np.nanmean(u)) for k, u in rows[name].items()},
                           work=distribution(cost + visits), touched=distribution(hits),
                           postings=int(item.nnz + lex[1].nnz),
                           empty=int((np.diff(item.indptr) == 0).sum()), d_mean=item.nnz / len(docs))
        if name not in ('zero', 'Raw'):
            for k in ('hits', 'visits', 'counts'):
                check(np.array_equal(saved[loc + '_Raw_' + k], saved[loc + '_' + name + '_' + k]),
                      'Unequal support or work')
        print(loc, name, len(docs), item.nnz)
    if loc == 'jp':
        check(abs(stats['zero']['known_e_100'] - .8368315406135719) < 1.e-12
              and stats['zero']['work']['p95'] == 337908., 'x01 mismatch')
    diffs = {}
    for arm in ('zero', 'Raw', 'Linear', 'Sham'):
        diffs[arm] = {}
        for metric, a in rows[arm].items():
            valid = np.isfinite(a)
            check(np.array_equal(valid, np.isfinite(rows['Curve'][metric])), 'Paired inputs')
            diffs[arm][metric] = delta(rows['Curve'][metric][valid], a[valid])
    return dict(documents=len(docs), lexical=int(lex[1].nnz), source=source, stats=stats, diffs=diffs)


def run(out):
    sha, _, cfg = parent()
    check(sha == '617fef293f3afc848b78acdeb809cb41a89d7b297aa4bc6106fea3f850b740b6', 'Budget')
    for key, h in cfg['source'].items():
        check(digest(base.raw(key)) == h, 'TRAIN provenance')
    saved = {}
    inputs, trained = {}, {}
    for loc in ('jp', 'es'):
        inputs[loc], trained[loc] = prepare(loc, cfg)
    markets = {loc: market(loc, inputs[loc], other, trained[other], saved)
               for loc, other in [('jp', 'es'), ('es', 'jp')]}
    with (out / 'scores.npz').open('xb') as stream:
        np.savez(stream, **saved)
    return dict(**decide(markets), markets=markets, train=trained, parent=sha,
                scores=digest(out / 'scores.npz'),
                code={p.name: digest(p) for p in base.CODE.iterdir() if p.is_file()})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('evaluation')
    args = parser.parse_args()
    check(args.evaluation.isalnum()
          and os.environ.get('CUDA_VISIBLE_DEVICES') == '-1', 'CPU only')
    with (base.ROOT / 'gpu0.lock').open('a') as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        out = base.ROOT / 'results' / args.evaluation
        out.mkdir()
        start = time.monotonic()
        try:
            report = run(out)
            base.save(out / 'receipt.json', dict(**report, elapsed=time.monotonic() - start))
            sig = digest(out / 'receipt.json')
            print(json.dumps(dict(checks=report['checks'], receipt=sig)), flush=True)
            base.save(out / 'done.json', dict(receipt=sig))
        except BaseException:
            base.save(out / 'failure.json', dict(trace=traceback.format_exc()))
            raise


if __name__ == '__main__':
    main()
