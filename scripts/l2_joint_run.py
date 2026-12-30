"""Cross-market fit and post-FP16 scoring of corrections on z1901."""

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
from l2_allocate import compress
from l2_joint import apply, decide, groups, moments, solve
from l2_gap import lexical
from l2_metrics import delta, describe, evaluate
from l2_probe_run import BUDGET, parent, read
import l2_screen as base

FIT = 1536


def prepare(loc, cfg, before):
    qs, docs, sizes, y = base.panel(loc, FIT, cfg)
    info = read(BUDGET / 'receipt.json')['markets'][loc]
    check(info['cap'] == {'jp': 348, 'es': 271}[loc], 'Changed cap')
    c = info['calibration']
    q = sparse.load_npz(BUDGET / (loc + '-multi-q.npz'))[:FIT]
    d = cut(sparse.load_npz(BUDGET / (loc + '-multi-d.npz'))[:len(docs)], info['cap'])
    arms, budget = compress(q, d)
    check(budget == before['budget'], 'Allocation drift')
    kept = arms['Energy']
    bins = groups(d, kept)
    grams = moments(q, d, kept, bins, sizes, c['scale']['matched'])
    fit = {key: solve(gram) for key, gram in grams.items()}
    for report in fit.values():
        a = np.r_[report['u'], -1.]
        report['joint_loss'] = float(a @ grams['Joint'] @ a)
    print(loc, 'KKT checked', flush=True)
    return (qs, docs, sizes, y, info, q, d, arms['Cap'], kept, bins), fit


def market(loc, inputs, source, fit, saved, history):
    check({source, loc} == {'es', 'jp'}, 'Wrong market')
    qs, docs, sizes, y, info, q, d, cap, kept, bins = inputs
    c = info['calibration']
    arms = dict(zero=d, Cap=cap, Energy=kept)
    for key, report in fit.items():
        item = apply(kept, bins, np.array(report['u']))
        check(np.array_equal(item.indptr, kept.indptr) and np.array_equal(item.indices, kept.indices),
              'Changed support')
        arms[key] = item
    orig = np.load(BUDGET / (loc + '-lexical.npy'), allow_pickle=False)[:len(docs)]
    lex = lexical(qs, docs, loc)
    cost = postings(*lex)
    words = lex[1].tocsc().T
    saved[loc + '_grade'] = y
    saved[loc + '_sizes'] = sizes
    saved[loc + '_lex'] = cost
    stats, rows = {}, {}
    cuts = sizes.cumsum()
    for name, item in arms.items():
        right = item.tocsc().T
        z, hits = np.empty(len(docs)), np.empty(FIT)
        visits = postings(q, item)
        people = []
        for a in range(0, FIT, 16):
            b = a + 16
            dot = (q[a:b] @ right).toarray()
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
        dot = np.asarray(q[np.repeat(np.arange(FIT), sizes)].multiply(item).sum(axis=1)).ravel()
        local = dot / c['scale']['matched'] + c['alpha'] * orig / c['scale']['lexical']
        check(np.allclose(local, z, rtol=1.e-5, atol=2.e-6), 'Slate')
        ndcg, strict = evaluate(local, y, sizes).T
        rows[name] = dict(ndcg=ndcg, strict=strict, known_e_100=np.array(people))
        saved.update({loc + '_' + name + '_' + k: value for k, value in dict(
            local=local, people=people, visits=visits, hits=hits, counts=np.diff(item.indptr)).items()})
        change = local - saved[loc + '_zero_local']
        var = np.array([np.var(change[i - n:i]) for i, n in zip(cuts, sizes, strict=True)])
        rows[name]['variance'] = var
        stats[name] = dict(**{k: float(np.nanmean(u)) for k, u in rows[name].items()},
                           work=distribution(cost + visits), touched=distribution(hits),
                           postings=int(item.nnz + lex[1].nnz),
                           empty=int((np.diff(item.indptr) == 0).sum()), d_mean=item.nnz / len(docs))
        for field in ('visits', 'hits', 'counts', 'people', 'local'):
            if name in fit and field in ('people', 'local'):
                continue
            old = 'Energy' if name in fit else name
            check(np.array_equal(history[loc + '_' + old + '_' + field],
                                 saved[loc + '_' + name + '_' + field], equal_nan=True), 'Replay mismatch')
        print(loc, name, len(docs), item.nnz)
    diffs = {}
    for arm in sorted(arms.keys() - {'Joint'}):
        diffs[arm] = {}
        for metric, a in rows[arm].items():
            valid = np.isfinite(a)
            current = rows['Joint'][metric]
            check(np.array_equal(valid, np.isfinite(current)), 'Paired inputs')
            diffs[arm][metric] = delta(current[valid], a[valid])
    return dict(documents=len(docs), lexical=int(lex[1].nnz), source=source,
                counts=np.bincount(bins[kept.indices], minlength=6).tolist(),
                stats=stats, diffs=diffs)


def run(out):
    p = base.ROOT / 'results' / 'z1901'
    sig = '0761ecffb33098d281c4bec854426af3fbd6fbaeb16e0074f692f7019058f9f5'
    check(read(p / 'done.json')['receipt'] == digest(p / 'receipt.json') == sig
          and not (p / 'failure.json').exists(), 'Allocation parent')
    old = read(p / 'receipt.json')
    sha, _, cfg = parent()
    check(sha == old['parent'] and digest(p / 'scores.npz') == old['scores'], 'Provenance')
    for key, h in cfg['source'].items():
        check(digest(base.raw(key)) == h, 'TRAIN provenance')
    inputs, trained, saved = {}, {}, {}
    for loc in ('jp', 'es'):
        inputs[loc], trained[loc] = prepare(loc, cfg, old['markets'][loc])
    with np.load(p / 'scores.npz', allow_pickle=False) as history:
        markets = {loc: market(loc, inputs[loc], src, trained[src], saved, history)
                   for loc, src in [('jp', 'es'), ('es', 'jp')]}
    with (out / 'scores.npz').open('xb') as stream:
        np.savez(stream, **saved)
    return dict(**decide(markets), markets=markets, parent=sig, train=trained,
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
